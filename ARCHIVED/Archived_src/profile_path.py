# Fit the measured blade edge into a continuous multi-radius profile.

import numpy as np
from scipy.optimize import least_squares


from src.clean_data import prepare_raw_points


def fit_blade_profile(
    cleaned_data,
    radii_inches,
    chord_error_mm=0.01,
    show_progress=False,
    minimum_section_fraction=0.05
):
    """
    Fit a multi-radius blade profile to the measured points.

    Parameters:
    - cleaned_data: Dictionary containing the cleaned measurement points
    - radii_inches: ordered list of 2 or 3 radii, toe to heel
    - chord_error_mm: maximum deviation between an arc and its sampled chords
    - show_progress: print candidate transitions, errors and validation progress

    Returns:
    - Model dictionary with validity, reasons, exact centers/radii, transitions,
      predictions and residual metrics. This is not a machining approval.

    Sections default to at least 5% of the measured X span and five points.
    Validation uses the tracing noise estimate from Step 2. Transition stability
    is assessed across initial guesses, not as a statistical confidence interval.
    """

    # -------------------------------------------------------
    # STEP 1: VALIDATE INPUT DATA
    # -------------------------------------------------------

    if not np.isfinite(chord_error_mm) or chord_error_mm <= 0:
        raise ValueError("chord_error_mm must be positive and finite.")

    radii_inches = np.asarray(radii_inches, dtype=float)
    if (radii_inches.ndim != 1 or len(radii_inches) not in (2, 3)
            or not np.all(np.isfinite(radii_inches)) or np.any(radii_inches <= 0)):
        raise ValueError("Supply two or three positive finite radii in inches.")
    if not isinstance(cleaned_data, dict):
        cleaned_data = prepare_raw_points(cleaned_data)

    # Convert radii from inches to millimeters.
    radii_mm = [r * 25.4 for r in radii_inches]
    if (not np.isfinite(minimum_section_fraction)
            or not 0 < minimum_section_fraction < 1 / len(radii_mm)):
        raise ValueError("Minimum section fraction must be positive and leave room for all arcs.")

    # -------------------------------------------------------
    # STEP 2: PREPARE RAW POINTS
    # -------------------------------------------------------

    normalized_points_mm = cleaned_data["normalized_points_mm"]
    normalization_origin_mm = cleaned_data["normalization_origin_mm"]
    measurement_uncertainty_mm = cleaned_data["tracing_noise_mm"]
    # Use normalized_points_mm for fitting and add normalization_origin_mm
    # to restore blade coordinates. Review flagged measurements before removal
    # calculations: an isolated deviation can still represent real damage.

    # -------------------------------------------------------
    # STEP 3: INITIALIZE MULTI-RADIUS MODEL
    # -------------------------------------------------------

    x, z = normalized_points_mm.T
    xmin, xmax = x[0], x[-1]
    span = xmax - xmin

    # Each radius section must occupy at least 5% of the measured X span.
    minimum_section = minimum_section_fraction * span
    count = len(radii_mm)
    radii = np.asarray(radii_mm)

    def transition_positions(parameters):
        first = xmin + minimum_section + parameters[0] * (span - count * minimum_section)
        if count == 2:
            return np.array([first])
        # The second fraction allocates the remaining middle/heel span.
        second = first + minimum_section + parameters[3] * (
            xmax - first - 2 * minimum_section)
        return np.array([first, second])

    def construct_arcs(parameters, curvature):
        transitions = transition_positions(parameters)
        tangent = parameters[2]
        point = np.array([transitions[0], parameters[1]])
        centers = [point + curvature * radii[0] * np.array([-np.sin(tangent), np.cos(tangent)]),
                   point + curvature * radii[1] * np.array([-np.sin(tangent), np.cos(tangent)])]
        if count == 3:
            dx = transitions[1] - centers[1][0]
            # Clipping is used only to keep optimizer trial evaluations finite.
            root = np.sqrt(max(radii[1] ** 2 - dx ** 2, 1e-12))
            point = np.array([transitions[1], centers[1][1] - curvature * root])
            tangent = np.arctan2(curvature * dx, root)
            centers.append(point + curvature * radii[2] * np.array([-np.sin(tangent), np.cos(tangent)]))
        return transitions, np.asarray(centers)

    def evaluate_profile(parameters, curvature, query_x):
        transitions, centers = construct_arcs(parameters, curvature)
        indices = np.searchsorted(transitions, query_x, side="right")
        dx = query_x - centers[indices, 0]
        roots = np.sqrt(np.maximum(radii[indices] ** 2 - dx ** 2, 1e-12))
        return centers[indices, 1] - curvature * roots

    def calculate_domain_margins(parameters, curvature):
        transitions, centers = construct_arcs(parameters, curvature)
        boundaries = np.r_[xmin, transitions, xmax]
        # Both endpoints must stay clear of a vertical tangent on each arc.
        return np.concatenate([
            radii[i] * 0.999 - np.abs(boundaries[i:i + 2] - centers[i, 0])
            for i in range(count)])

    lower_bounds = [0.0, z.min() - span, -1.2] + ([0.0] if count == 3 else [])
    upper_bounds = [1.0, z.max() + span, 1.2] + ([1.0] if count == 3 else [])
    # Coarse-to-fine initialization. Score candidates using actual measured
    # points, with the transition fractions fixed during coarse refinement.
    # Search both curvature orientations and retain distinct promising starts.
    scale_for_search = measurement_uncertainty_mm
    fractions = np.linspace(0.02, 0.98, 13 if count == 2 else 9)
    candidate_starts = []
    if show_progress:
        print(f"\nCoarse search: {count} arcs, minimum section {minimum_section:.3f} mm", flush=True)
    for first_fraction in fractions:
        second_fractions = fractions if count == 3 else (None,)
        for second_fraction in second_fractions:
            guess = np.array(
                [first_fraction, 0.0, 0.0] +
                ([second_fraction] if count == 3 else []), dtype=float)
            transition_x = transition_positions(guess)[0]
            nearest = np.argsort(np.abs(x - transition_x))[:min(15, len(x))]
            slope, intercept = np.polyfit(
                x[nearest] - transition_x, z[nearest], 1)
            guess[1] = np.clip(intercept, lower_bounds[1] + 1e-8,
                               upper_bounds[1] - 1e-8)
            guess[2] = np.clip(np.arctan(slope), -1.19, 1.19)

            for trial_curvature in (-1, 1):
                # With transition fractions held fixed, fit height and tangent.
                def coarse_residuals(height_tangent):
                    trial = guess.copy()
                    trial[1:3] = height_tangent
                    data = (evaluate_profile(trial, trial_curvature, x) - z) / scale_for_search
                    margins = calculate_domain_margins(trial, trial_curvature)
                    domain = 1000 * np.minimum(margins, 0) / scale_for_search
                    return np.r_[data, domain]

                coarse = least_squares(
                    coarse_residuals, guess[1:3],
                    bounds=([lower_bounds[1], lower_bounds[2]],
                            [upper_bounds[1], upper_bounds[2]]),
                    loss="soft_l1", f_scale=1.0, max_nfev=300,
                    x_scale="jac")
                trial = guess.copy()
                trial[1:3] = coarse.x
                if (np.all(np.isfinite(trial)) and
                        np.all(calculate_domain_margins(trial, trial_curvature) > 0)):
                    errors = (evaluate_profile(trial, trial_curvature, x) - z) / scale_for_search
                    cost = np.sum(np.sqrt(1 + errors**2) - 1)
                    candidate_starts.append((cost, trial))

    # Keep the best candidates and a spatially diverse subset of candidates.
    # The latter prevents a tight cluster of near-identical starts from
    # displacing plausible solutions elsewhere in the allowed transition range.
    candidate_starts.sort(key=lambda item: item[0])
    initial_guesses = []
    selected_bins = set()
    for _, candidate in candidate_starts:
        cell = tuple(np.floor(candidate[[0, 3]] * 5).astype(int)) if count == 3 else (
            int(np.floor(candidate[0] * 8)),)
        if cell not in selected_bins:
            selected_bins.add(cell)
            initial_guesses.append(candidate)
        if len(initial_guesses) >= (24 if count == 3 else 12):
            break

    # Fallback initialization in case preliminary fixed-transition fits fail.
    if not initial_guesses:
        raise ValueError("No valid coarse candidate geometry found.")

    # -------------------------------------------------------
    # STEP 4: OPTIMIZE UNKNOWN GEOMETRY
    # -------------------------------------------------------
    solutions = []
    scale = measurement_uncertainty_mm
    candidate_number = 0
    total_candidates = 2 * len(initial_guesses)
    for curvature in (-1, 1):
        def residuals(parameters):
            data = (evaluate_profile(parameters, curvature, x) - z) / scale
            # The 1000 multiplier is a heuristic penalty, not a guarantee of
            # geometric validity. Invalid final solutions are rejected below.
            # FUTURE: enforce the circle domain using hard constraints instead.
            domain = 1000 * np.minimum(calculate_domain_margins(parameters, curvature), 0) / scale
            return np.r_[data, domain]

        for guess in initial_guesses:
            candidate_number += 1
            if show_progress:
                starting_x = transition_positions(guess) + normalization_origin_mm[0]
                print(f"Candidate {candidate_number}/{total_candidates}: curvature={curvature:+d}, "
                      f"starting transition X={np.round(starting_x, 3).tolist()} mm", flush=True)
            result = least_squares(
                residuals,
                guess,
                bounds=(lower_bounds, upper_bounds),
                loss="soft_l1",
                f_scale=1.0,
                max_nfev=1500,
                x_scale="jac"
            )
            if show_progress:
                candidate_transitions = transition_positions(result.x)
                candidate_lengths = np.diff(np.r_[xmin, candidate_transitions, xmax])
                candidate_errors = evaluate_profile(result.x, curvature, x) - z
                transition_indices = [0, 3] if count == 3 else [0]
                at_bound = any(result.x[i] < 1e-4 or result.x[i] > 1 - 1e-4
                               for i in transition_indices)
                valid_domain = np.all(calculate_domain_margins(result.x, curvature) > 0)
                print(f"  Converged={result.success}, valid domain={valid_domain}, "
                      f"transition bound={at_bound}, evaluations={result.nfev}", flush=True)
                print(f"  Transition X={np.round(candidate_transitions + normalization_origin_mm[0], 3).tolist()} mm; "
                      f"section lengths={np.round(candidate_lengths, 3).tolist()} mm", flush=True)
                print(f"  RMSE={np.sqrt(np.mean(candidate_errors ** 2)):.4f} mm; "
                      f"max error={np.max(np.abs(candidate_errors)):.4f} mm", flush=True)
            if (result.success and np.all(np.isfinite(result.x))
                    and np.all(calculate_domain_margins(result.x, curvature) > 0)):
                # Step 4D: verify the exact circle equation at every arc
                # endpoint, position/tangent continuity, and parameter bounds.
                transitions_trial, centers_trial = construct_arcs(result.x, curvature)
                section_boundaries = np.r_[xmin, transitions_trial, xmax]
                circle_ok = True
                for i in range(count):
                    for endpoint_x in section_boundaries[i:i + 2]:
                        dx = endpoint_x - centers_trial[i, 0]
                        endpoint_z = centers_trial[i, 1] - curvature * np.sqrt(
                            radii[i]**2 - dx**2)
                        radius_error = abs(np.hypot(
                            dx, endpoint_z - centers_trial[i, 1]) - radii[i])
                        circle_ok &= radius_error <= 1e-8 * max(1.0, radii[i])

                continuity_ok = True
                for i, transition_x in enumerate(transitions_trial):
                    heights, angles = [], []
                    for j in (i, i + 1):
                        dx = transition_x - centers_trial[j, 0]
                        root = np.sqrt(radii[j]**2 - dx**2)
                        heights.append(centers_trial[j, 1] - curvature * root)
                        angles.append(np.arctan2(curvature * dx, root))
                    continuity_ok &= (abs(heights[0] - heights[1]) <= 1e-6 and
                                      abs(angles[0] - angles[1]) <= 1e-6)

                # Relative bound distances work with parameters of unlike units.
                lo, hi = np.asarray(lower_bounds), np.asarray(upper_bounds)
                relative_margin = np.minimum((result.x - lo)/(hi - lo),
                                             (hi - result.x)/(hi - lo))
                # Keep boundary fits for diagnostics. Step 5 rejects them with
                # a specific reason instead of reporting failed convergence.
                if not (circle_ok and continuity_ok):
                    if show_progress:
                        print("  Discarded: circle geometry or tangency check failed.", flush=True)
                    continue

                errors = evaluate_profile(result.x, curvature, x) - z
                cost = np.sum(np.sqrt(1 + (errors / scale) ** 2) - 1)
                solutions.append((cost, result, curvature, errors))

    # Step 4D: test whether the leading fit is stable under plausible
    # measurement perturbations. Refit with the same radii and curvature.
    # Failure prevents Step 5 from declaring the fit validated.
    stability_failed = False
    if solutions:
        if show_progress:
            print(f"\nRetained {len(solutions)} candidates. Checking stability with 16 perturbations...", flush=True)
        solutions.sort(key=lambda entry: entry[0])
        leading = solutions[0]
        reference_transitions = transition_positions(leading[1].x)
        rng = np.random.default_rng(0)  # reproducible validation
        tested_transitions = []
        stable = True
        for _ in range(16):
            perturbed_z = z + rng.normal(0.0, scale, size=z.shape)
            best_parameters = leading[1].x.copy()
            best_curvature = leading[2]

            def perturbed_residuals(parameters):
                data = (evaluate_profile(parameters, best_curvature, x) - perturbed_z) / scale
                domain = 1000 * np.minimum(
                    calculate_domain_margins(parameters, best_curvature), 0) / scale
                return np.r_[data, domain]

            test_result = least_squares(
                perturbed_residuals, best_parameters,
                bounds=(lower_bounds, upper_bounds),
                loss="soft_l1", f_scale=1.0, max_nfev=1500, x_scale="jac")
            if not (test_result.success and np.all(np.isfinite(test_result.x))
                    and np.all(calculate_domain_margins(test_result.x, best_curvature) > 0)):
                stable = False
                break
            tested_transitions.append(transition_positions(test_result.x))

        if stable:
            tested_transitions = np.asarray(tested_transitions)
            stable = (np.all(np.ptp(tested_transitions, axis=0) <= 0.05 * span)
                      and np.all(np.abs(tested_transitions - reference_transitions)
                                 <= 0.05 * span))
        if not stable:
            stability_failed = True
        if show_progress:
            print(f"Transition stability passed={stable}", flush=True)

    # -------------------------------------------------------
    # STEP 5: VALIDATE FIT
    # -------------------------------------------------------
    if not solutions:
        return {
            "status": "failed",
            "valid": False,
            "reasons": ["No converged model spans the measured region."],
            "prepared_data": cleaned_data,
            "arcs": [],
            "profile_points_mm": np.empty((0, 2), dtype=float),
            "chord_error_mm": float(chord_error_mm),
        }
    solutions.sort(key=lambda solution: solution[0])
    best_cost, best, curvature, errors = solutions[0]
    transitions, centers = construct_arcs(best.x, curvature)
    boundaries = np.r_[xmin, transitions, xmax]
    reasons = []
    if stability_failed:
        reasons.append("Transition locations are unstable under measurement perturbations.")
    section_counts = np.bincount(np.searchsorted(transitions, x, side="right"), minlength=count)
    if np.any(section_counts < 5):
        reasons.append("At least one arc has fewer than five supporting measurements.")
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    median_absolute = float(np.median(np.abs(errors)))
    maximum_absolute = float(np.max(np.abs(errors)))
    if rmse > 3 * scale or maximum_absolute > 6 * scale:
        reasons.append("Residuals exceed the assumed tracing uncertainty.")
    comparable = []
    for solution in solutions:
        if solution[0] <= best_cost + max(1.0, 0.01 * best_cost):
            comparable.append(solution)
    alternatives = np.asarray([transition_positions(solution[1].x) for solution in comparable])
    transition_spread = np.ptp(alternatives, axis=0)
    if np.any(transition_spread > 0.05 * span):
        reasons.append("Comparable fits disagree on transition locations.")
    if any(solution[2] != curvature for solution in comparable):
        reasons.append("Curvature direction is ambiguous.")
    transition_indices = [0, 3] if count == 3 else [0]
    distance_to_bounds = np.minimum(
        best.x - np.asarray(lower_bounds),
        np.asarray(upper_bounds) - best.x
    )
    if np.any(distance_to_bounds[transition_indices] < 1e-4):
        reasons.append("A transition reached its section-length bound.")
    relative_margin = distance_to_bounds / (np.asarray(upper_bounds) - np.asarray(lower_bounds))
    if np.any(relative_margin[[1, 2]] < 1e-4):
        reasons.append("The fitted height or tangent reached its allowed bound.")

    position_errors, tangent_errors = [], []
    for i, transition_x in enumerate(transitions):
        heights, slopes = [], []
        for j in (i, i + 1):
            dx = transition_x - centers[j, 0]
            root = np.sqrt(radii[j] ** 2 - dx ** 2)
            heights.append(centers[j, 1] - curvature * root)
            slopes.append(curvature * dx / root)
        position_errors.append(abs(heights[0] - heights[1]))
        tangent_errors.append(abs(np.arctan(slopes[0]) - np.arctan(slopes[1])))
    if max(position_errors) > 1e-6 or max(tangent_errors) > 1e-6:
        reasons.append("Arc continuity validation failed.")
    if show_progress:
        print("Final fit: " + ("; ".join(reasons) if reasons else "validated"), flush=True)

    transition_points = np.column_stack((
        transitions,
        evaluate_profile(best.x, curvature, transitions)
    )) + normalization_origin_mm
    predicted_points = np.column_stack((
        x,
        evaluate_profile(best.x, curvature, x)
    )) + normalization_origin_mm

    fit_quality = {
        "rmse_mm": rmse,
        "maximum_absolute_residual_mm": maximum_absolute,
        "median_absolute_residual_mm": median_absolute,
        "transition_spread_mm": transition_spread,
        "position_continuity_errors_mm": position_errors,
        "tangent_continuity_errors_rad": tangent_errors,
        "section_point_counts": section_counts,
        "successful_initializations": len(solutions),
    }

    fitted_geometry = {
        "status": "unreliable" if reasons else "fit_validated",
        "valid": not reasons,
        "reasons": reasons,
        "parameters": best.x.copy(),
        "curvature_direction": curvature,
        "radii_mm": radii.copy(),
        "centers_mm": centers + normalization_origin_mm,
        "transition_points_mm": transition_points,
        "section_x_bounds_mm": boundaries + normalization_origin_mm[0],
        "predicted_points_mm": predicted_points,
        "fit_quality": fit_quality,
        "prepared_data": cleaned_data,
        "sharpening_region_confirmed": cleaned_data["sharpening_region_confirmed"],
    }

    # -------------------------------------------------------
    # STEP 6: GENERATE GEOMETRY
    # -------------------------------------------------------

    # Keep the best-fit diagnostics, but do not generate a path for a poor fit.
    fitted_geometry["arcs"] = []
    fitted_geometry["profile_points_mm"] = np.empty((0, 2), dtype=float)
    fitted_geometry["chord_error_mm"] = float(chord_error_mm)

    if not fitted_geometry["valid"]:
        return fitted_geometry

    sampled_sections = []

    # Sample each circle by angle so every chord meets the requested tolerance.
    for i, radius in enumerate(radii):
        center = centers[i]
        section_x = boundaries[i:i + 2]
        section_z = center[1] - curvature * np.sqrt(
            radius ** 2 - (section_x - center[0]) ** 2
        )
        endpoints = np.column_stack((section_x, section_z))
        offsets = endpoints - center
        start_angle = np.arctan2(offsets[0, 1], offsets[0, 0])
        end_angle = np.arctan2(offsets[1, 1], offsets[1, 0])

        # Select the short sweep in the direction of increasing X.
        sweep_angle = (end_angle - start_angle + np.pi) % (2 * np.pi) - np.pi
        max_angle = 4 * np.arcsin(np.sqrt(min(chord_error_mm / (2 * radius), 0.5)))
        segment_count = max(1, int(np.ceil(abs(sweep_angle) / max_angle)))
        angles = np.linspace(start_angle, start_angle + sweep_angle, segment_count + 1)
        section_points = center + radius * np.column_stack((np.cos(angles), np.sin(angles)))

        # Preserve exact endpoints and store geometry in blade-local coordinates.
        section_points[0] = endpoints[0]
        section_points[-1] = endpoints[1]
        section_points += normalization_origin_mm
        sweep_direction = "counterclockwise" if sweep_angle > 0 else "clockwise"

        fitted_geometry["arcs"].append({
            "radius_mm": float(radius),
            "center_mm": center + normalization_origin_mm,
            "start_point_mm": section_points[0].copy(),
            "end_point_mm": section_points[-1].copy(),
            "sweep_direction": sweep_direction,
            "sweep_angle_rad": float(sweep_angle),
            "arc_length_mm": float(radius * abs(sweep_angle)),
        })

        # Include each shared transition once in the complete path.
        if i > 0:
            section_points = section_points[1:]
        sampled_sections.append(section_points)

    fitted_geometry["profile_points_mm"] = np.vstack(sampled_sections)
    return fitted_geometry
