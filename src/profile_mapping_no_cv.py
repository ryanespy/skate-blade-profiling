"""Fit probed (X, Z) surface points to tangent rocker sections.

File loading belongs to the caller. No points are removed, no stylus correction
is inferred, and no machining commands are generated.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2


def fit_blade_profile(
    points_mm,
    radii_mm,
    *,
    measurement_uncertainty_mm,
    max_rmse_mm=0.075,
    max_error_mm=0.1,
    max_transition_uncertainty_mm,
    surface_points_confirmed=False,
    minimum_section_length_mm=5.0,
    minimum_section_points=8,
    expected_spacing_mm=0.5,
    spacing_tolerance_mm=0.05,
    bootstrap_samples=40,
    random_seed=0,
    radius_flexible=False,
    radius_tolerance=0.05,
):
    """Return fitted geometry, diagnostics and a geometry-only acceptance flag.

    Supply an Nx2 array in strictly increasing X order, radii ordered along X
    (two or three, in mm), and application-specific acceptance limits in mm.
    Measurement uncertainty is a positive one-sigma Z uncertainty, supplied from
    probe calibration/repeatability rather than inferred from fitting residuals.
    Coordinates must already describe the surface, not an uncompensated tip center.
    The maximum permitted Z deviation is 0.1 mm (callers may tighten it).
    With radius_flexible=True, each radius is fitted independently within
    +/-radius_tolerance of its supplied value (0.01 through 0.99 inclusive).
    Otherwise the supplied radii are fixed and radius_tolerance is ignored.
    Acceptance requires max observed error + 1.96 * probe sigma <= that limit.
    This is a pointwise uncertainty allowance, not a simultaneous guarantee for
    the entire physical blade or the unmeasured regions between probe points.

    ``potentially_uploadable`` requires every geometry check to pass and explicit
    surface-point confirmation. It does not approve fixturing or material removal.
    ``transition_intervals_mm`` are conservative stability envelopes combining
    local linearized 95% intervals, perturbation refits and comparable solutions;
    they are conditional on the radius bounds (or fixed radii), tangent-join
    model and independent Z noise.
    They do not include systematic calibration error or uncertain X coordinates.
    """
    points = np.array(points_mm, dtype=float, copy=True)
    radii = np.array(radii_mm, dtype=float, copy=True)
    if not isinstance(radius_flexible, (bool, np.bool_)):
        raise ValueError("radius_flexible must be a boolean.")
    if radius_flexible and (not np.isfinite(radius_tolerance)
                            or not 0.01 <= radius_tolerance <= 0.99):
        raise ValueError("radius_tolerance must be between 0.01 and 0.99 inclusive.")
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 6
            or not np.all(np.isfinite(points))):
        raise ValueError("Provide at least six finite (X, Z) measurements in mm.")
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ValueError("X must be strictly increasing; resolve duplicates before fitting.")
    if (radii.ndim != 1 or len(radii) not in (2, 3)
            or not np.all(np.isfinite(radii)) or np.any(radii <= 0)):
        raise ValueError("Supply two or three positive radii in mm, ordered along X.")
    positive = (measurement_uncertainty_mm, max_rmse_mm, max_error_mm,
                max_transition_uncertainty_mm, minimum_section_length_mm,
                expected_spacing_mm, spacing_tolerance_mm)
    if any(not np.isfinite(value) or value <= 0 for value in positive):
        raise ValueError("Uncertainty, tolerances, spacing and section length must be positive.")
    if max_error_mm > 0.1:
        raise ValueError("Maximum-error tolerance cannot exceed 0.1 mm.")
    if max_rmse_mm > 0.075:
        raise ValueError("RMSE tolerance cannot exceed 0.075 mm.")
    if (not isinstance(minimum_section_points, (int, np.integer))
            or minimum_section_points < 3):
        raise ValueError("minimum_section_points must be an integer of at least three.")
    if not isinstance(bootstrap_samples, (int, np.integer)) or bootstrap_samples < 30:
        raise ValueError("Use at least 30 perturbation refits for stability evaluation.")

    origin = points.mean(axis=0)
    x, z = (points - origin).T
    count = len(radii)
    xmin, xmax = x[0], x[-1]
    span = xmax - xmin
    minimum = float(minimum_section_length_mm)
    if span <= count * minimum or len(points) < count * minimum_section_points:
        raise ValueError("Insufficient measured span or points for the requested sections.")
    sigma = float(measurement_uncertainty_mm)

    # Fractions enforce ordered, nonzero sections. Height and tangent at the
    # first join place every subsequent circle with exact position/tangent joins.
    parameter_count = 4 if count == 3 else 3

    def fitted_radii(p):
        return radii * p[parameter_count:] if radius_flexible else radii

    def geometry(p, direction):
        radii = fitted_radii(p)
        first = xmin + minimum + p[0] * (span - count * minimum)
        transitions = [first]
        if count == 3:
            transitions.append(first + minimum + p[3] * (xmax - first - 2 * minimum))
        tangent = p[2]
        join = np.array([first, p[1]])
        normal = np.array([-np.sin(tangent), np.cos(tangent)])
        centers = [join + direction * radius * normal for radius in radii[:2]]
        if count == 3:
            dx = transitions[1] - centers[1][0]
            root = np.sqrt(max(radii[1] ** 2 - dx ** 2, 1e-12))
            join = np.array([transitions[1], centers[1][1] - direction * root])
            normal = np.array([-direction * dx, root]) / radii[1]
            centers.append(join + direction * radii[2] * normal)
        return np.asarray(transitions), np.asarray(centers)

    def evaluate(p, direction, query_x):
        radii = fitted_radii(p)
        transitions, centers = geometry(p, direction)
        indices = np.searchsorted(transitions, query_x, side="right")
        dx = query_x - centers[indices, 0]
        return centers[indices, 1] - direction * np.sqrt(
            np.maximum(radii[indices] ** 2 - dx ** 2, 1e-12))

    def margins(p, direction):
        radii = fitted_radii(p)
        transitions, centers = geometry(p, direction)
        boundaries = np.r_[xmin, transitions, xmax]
        return np.concatenate([radii[i] * 0.999 - np.abs(
            boundaries[i:i + 2] - centers[i, 0]) for i in range(count)])

    lower = np.array([0, z.min() - span, -1.4] + ([0] if count == 3 else []))
    upper = np.array([1, z.max() + span, 1.4] + ([1] if count == 3 else []))
    if radius_flexible:
        lower = np.r_[lower, np.full(count, 1 - radius_tolerance)]
        upper = np.r_[upper, np.full(count, 1 + radius_tolerance)]

    def solve(start, direction, target):
        def residual(p):
            # Clipping only protects optimizer trials. Final geometry must pass
            # the circle-domain check; invalid trials cannot be accepted.
            return np.r_[(evaluate(p, direction, x) - target) / sigma,
                         1000 * np.minimum(margins(p, direction), 0) / sigma]
        return least_squares(residual, start, bounds=(lower, upper),
                             x_scale="jac", max_nfev=1000)

    def usable(result, direction):
        return (result.success and np.all(np.isfinite(result.x))
                and np.all(margins(result.x, direction) > 0))

    candidates = []
    fractions = np.linspace(0.05, 0.95, 5)
    for first in fractions:
        for second in (fractions if count == 3 else [None]):
            start = np.array([first, 0.0, 0.0] + ([second] if count == 3 else []))
            if radius_flexible:
                start = np.r_[start, np.ones(count)]
            join_x = geometry(start, 1)[0][0]
            nearby = np.argsort(np.abs(x - join_x))[:min(15, len(x))]
            slope, height = np.polyfit(x[nearby] - join_x, z[nearby], 1)
            start[1:3] = [height, np.clip(np.arctan(slope), -1.3, 1.3)]
            start = np.clip(start, lower + 1e-8, upper - 1e-8)
            for direction in (-1, 1):
                result = solve(start, direction, z)
                if usable(result, direction):
                    candidates.append((2 * result.cost, result, direction))
    if not candidates:
        return {"status": "failed", "accurate": False, "confident": False,
                "potentially_uploadable": False,
                "reasons": ["No converged, geometrically valid fit was found."],
                "measured_points_mm": points}

    candidates.sort(key=lambda item: item[0])
    score, best, direction = candidates[0]
    transitions, centers = geometry(best.x, direction)
    predicted = evaluate(best.x, direction, x)
    errors = z - predicted  # Positive means measured Z is above the fitted surface.
    sections = np.searchsorted(transitions, x, side="right")

    def metrics(values):
        return {"rmse_mm": float(np.sqrt(np.mean(values ** 2))),
                "max_absolute_error_mm": float(np.max(np.abs(values))),
                "mean_error_mm": float(np.mean(values))}

    quality = metrics(errors)
    # Budget probe uncertainty separately from fit error. A small residual alone
    # cannot establish the required accuracy when measurements are too uncertain.
    quality["probe_uncertainty_allowance_mm"] = 1.96 * sigma
    quality["max_error_with_probe_allowance_mm"] = quality["max_absolute_error_mm"] + 1.96 * sigma
    section_quality = []
    for i in range(count):
        values = errors[sections == i]
        section_quality.append({"point_count": len(values),
                                **(metrics(values) if len(values) else {})})
    accuracy_reasons, confidence_reasons = [], []
    if (quality["rmse_mm"] > max_rmse_mm or quality["max_absolute_error_mm"] > max_error_mm
            or any(s.get("rmse_mm", np.inf) > max_rmse_mm for s in section_quality)):
        accuracy_reasons.append("Whole-profile or section residuals exceed acceptance limits.")
    if quality["max_error_with_probe_allowance_mm"] > max_error_mm:
        accuracy_reasons.append(
            "Maximum Z error plus the probe uncertainty allowance exceeds "
            f"the {max_error_mm:.4f} mm accuracy limit.")
    if any(s["point_count"] < minimum_section_points for s in section_quality):
        confidence_reasons.append("An arc has too few supporting measurements.")
    if np.any(np.abs(np.diff(x) - expected_spacing_mm) > spacing_tolerance_mm):
        confidence_reasons.append("Measurement spacing contains gaps or differs from the configured spacing.")
    relative_margin = np.minimum(best.x - lower, upper - best.x) / (upper - lower)
    if np.any(relative_margin < 1e-4):
        confidence_reasons.append("A fitted parameter reached its allowed bound.")

    # Local covariance detects weakly identifiable joins even when every start
    # converges to the same answer. Never replace a singular inverse with false certainty.
    jacobian = best.jac[:len(x)]
    _, singular_values, right_vectors = np.linalg.svd(jacobian, full_matrices=False)
    identifiable = singular_values[-1] > singular_values[0] * 1e-10
    interval_low, interval_high = transitions.copy(), transitions.copy()
    if identifiable:
        covariance = (right_vectors.T / singular_values ** 2) @ right_vectors
        covariance *= max(1.0, score / max(1, len(x) - len(best.x)))
        gradient = np.zeros((count - 1, len(best.x)))
        for j in range(len(best.x)):
            step = 1e-5 * max(1.0, abs(best.x[j]))
            delta = np.zeros_like(best.x)
            delta[j] = step
            gradient[:, j] = (geometry(best.x + delta, direction)[0]
                              - geometry(best.x - delta, direction)[0]) / (2 * step)
        half_width = 1.96 * np.sqrt(np.maximum(np.diag(gradient @ covariance @ gradient.T), 0))
        interval_low -= half_width
        interval_high += half_width
    else:
        interval_low[:] = xmin
        interval_high[:] = xmax
        confidence_reasons.append("The fitted parameters are not independently identifiable.")

    comparable = [c for c in candidates if c[0] <= score + chi2.ppf(0.95, len(best.x))]
    alternatives = np.array([geometry(c[1].x, c[2])[0] for c in comparable])
    interval_low = np.minimum(interval_low, alternatives.min(axis=0))
    interval_high = np.maximum(interval_high, alternatives.max(axis=0))
    if any(c[2] != direction for c in comparable):
        confidence_reasons.append("Comparable fits disagree about curvature direction.")

    rng = np.random.default_rng(random_seed)
    sampled = []
    for _ in range(bootstrap_samples):
        # Use at least the observed residual scale, so model mismatch cannot
        # produce artificially narrow perturbation intervals.
        target = predicted + rng.normal(0, max(sigma, quality["rmse_mm"]), len(x))
        trial = solve(best.x, direction, target)
        if usable(trial, direction):
            sampled.append(geometry(trial.x, direction)[0])
    if len(sampled) != bootstrap_samples:
        confidence_reasons.append("Some measurement-perturbation refits failed.")
    if sampled:
        low, high = np.percentile(sampled, [2.5, 97.5], axis=0)
        interval_low = np.minimum(interval_low, low)
        interval_high = np.maximum(interval_high, high)
    uncertainty = np.maximum(transitions - interval_low, interval_high - transitions)
    if np.any(uncertainty > max_transition_uncertainty_mm):
        confidence_reasons.append("Transition uncertainty exceeds the configured limit.")
    if np.any(interval_low <= xmin) or np.any(interval_high >= xmax):
        confidence_reasons.append("Transition intervals extend outside the measured region.")
    if count == 3 and interval_high[0] >= interval_low[1]:
        confidence_reasons.append("Transition intervals overlap; the middle section is poorly resolved.")

    reasons = accuracy_reasons + confidence_reasons
    if not surface_points_confirmed:
        reasons.append("Confirm that points represent the surface with any stylus compensation applied.")
    boundaries = np.r_[xmin, transitions, xmax] + origin[0]
    return {
        "status": "accepted" if not reasons else "needs_review",
        "accurate": not accuracy_reasons,
        "confident": not confidence_reasons,
        "potentially_uploadable": not reasons,
        "reasons": reasons,
        "measured_points_mm": points,
        "predicted_points_mm": np.column_stack((x, predicted)) + origin,
        "residuals_z_mm": errors,
        "fit_quality": quality,
        "section_quality": section_quality,
        "radii_mm": fitted_radii(best.x).copy(),
        "centers_mm": centers + origin,
        "curvature_direction": direction,
        "section_x_bounds_mm": boundaries,
        "transition_points_mm": np.column_stack((transitions,
            evaluate(best.x, direction, transitions))) + origin,
        "transition_intervals_mm": np.column_stack((interval_low, interval_high)) + origin[0],
        "transition_uncertainty_mm": uncertainty,
        "successful_perturbation_refits": len(sampled),
        "acceptance_limits": {"max_rmse_mm": max_rmse_mm, "max_error_mm": max_error_mm,
            "max_transition_uncertainty_mm": max_transition_uncertainty_mm,
            "measurement_uncertainty_mm": sigma},
    }
