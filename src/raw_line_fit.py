"""Raw-data curve fitting with freely estimated radii and vertical Z residuals."""

THREE_RADII = True  # True: fit three circular arcs; False: fit two.

import numpy as np
from scipy.optimize import least_squares


def fit_raw_profile(points, *, minimum_section_fraction=0.05,
                    minimum_section_points=8):
    """Fit ordered (X, Z) points in any consistent length unit.

    THREE_RADII selects three arcs when True and two when False. Radii are
    estimated freely, without blade specifications. Arcs share a curvature
    direction and meet with continuous position and tangent. No points are
    removed. Outputs use the input units; residuals are measured minus fitted Z.
    In three-arc mode, arc 3 must exceed arcs 1 and 2 combined in both
    horizontal span and curved length. Arc numbering follows increasing X.
    Arc 3 must also have a strictly larger radius than arcs 1 and 2.

    Positive radius parameters range from 1e-4 to 1e8 times the X span;
    in three-arc mode the third parameter is an increment above the larger
    of the first two radii (so radius 3 can reach 2e8 times the span).
    These limits are numerical safeguards,
    not blade priors. Reaching those limits produces a warning. Warnings are
    diagnostic, not calibrated uncertainty intervals or machining approval.
    """
    if not isinstance(THREE_RADII, (bool, np.bool_)):
        raise ValueError('THREE_RADII must be a boolean.')
    count = 3 if THREE_RADII else 2
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2
            or not np.all(np.isfinite(points))):
        raise ValueError('Provide a finite Nx2 array of (X, Z) points.')
    if (not isinstance(minimum_section_points, (int, np.integer))
            or minimum_section_points < 3):
        raise ValueError('minimum_section_points must be an integer of at least 3.')
    if len(points) < count * minimum_section_points:
        raise ValueError('Not enough points to support every arc.')
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ValueError('X coordinates must be strictly increasing.')
    if not 0 < minimum_section_fraction < 1 / count:
        raise ValueError('minimum_section_fraction must be positive and less than 1 / arc count.')
    if count == 3 and minimum_section_fraction >= 0.25:
        raise ValueError('Three-arc length constraints require minimum_section_fraction < 0.25.')

    origin = points[0].copy()
    scale = np.ptp(points[:, 0])
    x, z = ((points - origin) / scale).T
    minimum = minimum_section_fraction
    joins_count = count - 1

    def boundaries(p):
        # Keep the second join strictly before the X midpoint, so the final
        # section occupies more horizontal span than the first two combined.
        last_join_limit = 0.5 - 1e-6 if count == 3 else 1 - minimum
        first = minimum + p[0] * (last_join_limit - (count - 1) * minimum)
        joins = [first]
        if count == 3:
            joins.append(first + minimum + p[1] * (last_join_limit - first - minimum))
        return np.r_[0, joins, 1]

    def fitted_radii(p):
        radii = np.exp(p[joins_count + 2:])
        if count == 3:
            # A positive increment enforces the ordering for every trial,
            # rather than only rejecting the final unconstrained solution.
            radii[2] += max(radii[0], radii[1])
        return radii

    def model(p, direction, query):
        bounds = boundaries(p)
        radii = fitted_radii(p)
        curvature = direction / radii
        sine = np.sin(p[joins_count + 1])
        height = p[joins_count]
        predicted = np.empty_like(query)
        centers, joins, violations = [], [], []
        for i in range(count):
            start_sine = sine
            end_sine = sine + curvature[i] * (bounds[i + 1] - bounds[i])
            violations.extend([max(abs(start_sine) - 0.999999, 0),
                               max(abs(end_sine) - 0.999999, 0)])
            root = np.sqrt(max(1 - start_sine ** 2, 1e-12))
            centers.append([bounds[i] - start_sine / curvature[i],
                            height + root / curvature[i]])
            mask = ((query >= bounds[i]) & (query <= bounds[i + 1]))
            dx = query[mask] - bounds[i]
            local_sine = start_sine + curvature[i] * dx
            # Rationalized circle equation avoids cancellation for large radii.
            predicted[mask] = height + dx * (start_sine + local_sine) / (
                root + np.sqrt(np.maximum(1 - local_sine ** 2, 1e-12)))
            width = bounds[i + 1] - bounds[i]
            height += width * (start_sine + end_sine) / (
                root + np.sqrt(max(1 - end_sine ** 2, 1e-12)))
            sine = end_sine
            if i < count - 1:
                joins.append([bounds[i + 1], height])
        return predicted, radii, np.asarray(centers), np.asarray(joins), np.asarray(violations)

    def lengths(p, direction):
        widths = np.diff(boundaries(p))
        radii = fitted_radii(p)
        sine = np.sin(p[joins_count + 1])
        curved = []
        for width, radius in zip(widths, radii):
            end_sine = sine + direction * width / radius
            # atan2 of the tangent-angle difference avoids subtracting nearly
            # equal angles for very large radii.
            a, b = np.clip([sine, end_sine], -1, 1)
            root_a, root_b = np.sqrt(np.maximum(1 - np.array([a, b]) ** 2, 0))
            cross = ((b - a) * root_a + a * (b - a) * (b + a)
                     / max(root_a + root_b, 1e-12))
            curved.append(radius * abs(np.arctan2(cross, root_a * root_b + a * b)))
            sine = end_sine
        return widths, np.asarray(curved)

    lower = np.r_[np.zeros(joins_count), z.min() - 10, -1.55,
                  np.full(count, np.log(1e-4))]
    upper = np.r_[np.ones(joins_count), z.max() + 10, 1.55,
                  np.full(count, np.log(1e8))]
    polynomial = np.polyfit(x, z, 2)
    radius_seed = np.clip(1 / max(abs(2 * polynomial[0]), 1e-6), 0.1, 1e6)
    candidates = []
    fractions = (0.15, 0.5, 0.85)
    for first in fractions:
        for second in (fractions if count == 3 else (None,)):
            for factor in (0.5, 2.0):
                start = np.r_[[first] + ([second] if count == 3 else []),
                              polynomial[2], np.arctan(polynomial[1]),
                              np.log(radius_seed * factor * np.linspace(0.7, 1.3, count))]
                start = np.clip(start, lower + 1e-8, upper - 1e-8)
                for direction in (-1, 1):
                    def residual(p):
                        fitted, _, _, _, violations = model(p, direction, x)
                        if count == 3:
                            _, curved = lengths(p, direction)
                            violations = np.r_[violations,
                                max(curved[0] + curved[1] + 1e-6 - curved[2], 0)]
                        return np.r_[fitted - z, 1000 * violations]

                    result = least_squares(residual, start, bounds=(lower, upper),
                                           x_scale='jac', max_nfev=1500,
                                           ftol=1e-11, xtol=1e-11, gtol=1e-11)
                    fitted, radii, centers, joins, violations = model(result.x, direction, x)
                    sections = np.searchsorted(joins[:, 0], x, side='right')
                    support = np.bincount(sections, minlength=count)
                    widths, curved = lengths(result.x, direction)
                    length_valid = (count == 2 or (
                        widths[2] > widths[0] + widths[1]
                        and curved[2] > curved[0] + curved[1]
                        and radii[2] > max(radii[:2])))
                    if (result.success and np.all(violations == 0)
                            and length_valid and np.all(support >= minimum_section_points)):
                        candidates.append((np.sum((z - fitted) ** 2), result, direction))
    if not candidates:
        raise RuntimeError('No converged, valid fit supports every arc and its length constraints. '
                           'Check section requirements and data.')
    candidates.sort(key=lambda candidate: candidate[0])
    score, best, direction = candidates[0]
    fitted, radii, centers, joins, _ = model(best.x, direction, x)
    errors = (z - fitted) * scale
    widths, curved = lengths(best.x, direction)
    sections = np.searchsorted(joins[:, 0], x, side='right')
    warnings = []
    singular = np.linalg.svd(best.jac[:len(x)], compute_uv=False)
    if singular[-1] <= singular[0] * 1e-8:
        warnings.append('Radii or transitions are weakly identifiable from these points.')
    margin = np.minimum(best.x - lower, upper - best.x) / (upper - lower)
    if np.any(margin < 1e-5):
        warnings.append('A fitted parameter reached a numerical or section-length bound.')
    # Treat fits within 1% of residual energy as comparable; retain a tiny
    # numerical floor for exact data. This is a heuristic, not a confidence test.
    for other_score, other, other_direction in candidates[1:]:
        if other_score > score + max(score * 0.01, len(x) * 1e-16):
            continue
        other_radii = model(other.x, other_direction, x)[1]
        if (np.any(np.abs(np.log(other_radii / radii)) > np.log(1.2))
                or other_direction != direction):
            warnings.append('Comparable fits have substantially different radii or curvature direction.')
            break
    return {
        'radii': radii * scale,
        'section_x_spans': widths * scale,
        'arc_lengths': curved * scale,
        'centers': centers * scale + origin,
        'transition_points': joins * scale + origin,
        'fitted_points': np.column_stack((points[:, 0], fitted * scale + origin[1])),
        'residuals_z': errors,
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'section_rmse': np.array([np.sqrt(np.mean(errors[sections == i] ** 2))
                                  for i in range(count)]),
        'section_point_counts': np.bincount(sections, minlength=count),
        'curvature_direction': direction,
        'warnings': warnings,
    }
