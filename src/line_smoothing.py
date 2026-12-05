"""Smooth measured surface points without prescribing blade geometry."""

SMOOTHING_TOLERANCE_MM = 0.05  # Maximum absolute Z deviation at retained points.
NEIGHBOR_TOLERANCE_MM = 0.1   # A point is kept if it is within this of a neighbour (1 mm spacing).

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize


def fit_blade_profile(points_mm, *, path_samples=1000):
    """Return the minimum-bending natural cubic spline within the Z tolerance.

    Input is an Nx2 array in mm with strictly increasing X. File loading stays
    with the caller. Points need Z agreement with at least one immediate neighbor.
    The objective is integral (d²Z/dX²)² dX, not constant circular curvature.
    Position, slope and second derivative are continuous at section joins.
    Tolerance applies at measured X coordinates, not unknown surface locations
    between them. No blade specifications or machining acceptance are inferred.

    Each section describes Z = a*t³ + b*t² + c*t + d, t = X - x_start_mm.
    Coefficients use mm coordinates. The returned spline can be evaluated at
    arbitrary X within the retained range; extrapolation is disabled.
    """
    points = np.array(points_mm, dtype=float, copy=True)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.all(np.isfinite(points))):
        raise ValueError('Provide at least three finite (X, Z) measurements in mm.')
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ValueError('X must be strictly increasing.')
    tolerance = SMOOTHING_TOLERANCE_MM
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('SMOOTHING_TOLERANCE_MM must be finite and nonnegative.')
    if not isinstance(path_samples, (int, np.integer)) or path_samples < 2:
        raise ValueError('path_samples must be an integer of at least two.')

    measured_x, measured_z = points.T
    # Allow for floating-point roundoff at the inclusive thresholds.
    adjacent_match = np.abs(np.diff(measured_z)) <= NEIGHBOR_TOLERANCE_MM + 1e-12
    outlier_mask = np.ones(len(points), dtype=bool)
    outlier_mask[:-1] &= ~adjacent_match
    outlier_mask[1:] &= ~adjacent_match
    x, z = points[~outlier_mask].T
    if len(x) < 2:
        raise ValueError('Outlier filtering left fewer than two points for the spline.')
    # Normalize X and remove a straight baseline for numerical conditioning.
    u = (x - x[0]) / (x[-1] - x[0])
    baseline = z[0] + u * (z[-1] - z[0])
    if len(x) == 2 or tolerance == 0:
        fitted_z = z.copy()
    else:
        values = (z - baseline) / tolerance
        basis = CubicSpline(u, np.eye(len(x)), bc_type='natural', axis=0)
        widths = np.diff(u)
        # Two-point Gauss integration exactly integrates products of the
        # piecewise-linear second derivatives of cubic basis functions.
        nodes = ((u[:-1] + u[1:])[:, None] / 2
                 + widths[:, None] / (2 * np.sqrt(3)) * np.array([-1, 1]))
        derivatives = basis(nodes.ravel(), 2)
        weights = np.repeat(widths / 2, 2)
        bending = derivatives.T @ (weights[:, None] * derivatives)
        bending /= np.max(np.diag(bending))

        def objective(v):
            return float(v @ bending @ v), 2 * bending @ v

        solution = minimize(objective, values, jac=True, method='SLSQP',
                            bounds=list(zip(values - 1, values + 1)),
                            options={'ftol': 1e-12, 'maxiter': 2000})
        if not solution.success:
            raise RuntimeError(f'Smoothing did not converge: {solution.message}')
        fitted_z = baseline + tolerance * solution.x
        # Remove roundoff at active bounds before constructing the final curve.
        fitted_z = np.clip(fitted_z, z - tolerance, z + tolerance)

    spline = CubicSpline(x, fitted_z, bc_type='natural', extrapolate=False)
    predicted_z = spline(measured_x)
    all_residuals = measured_z - predicted_z
    residuals = all_residuals[~outlier_mask]
    if np.max(np.abs(residuals)) > tolerance + 1e-10:
        raise RuntimeError('Smoothed curve exceeded the configured Z tolerance.')
    # Include every section boundary in the sampled path.
    path_x = np.unique(np.r_[np.linspace(x[0], x[-1], path_samples), x])
    sections = [
        {'type': 'cubic_spline', 'x_bounds_mm': np.array([x[i], x[i + 1]]),
         'start_point_mm': np.array([x[i], fitted_z[i]]),
         'end_point_mm': np.array([x[i + 1], fitted_z[i + 1]]),
         'coefficients': spline.c[:, i].copy()}
        for i in range(len(x) - 1)
    ]
    return {
        'status': 'smoothed',
        'measured_points_mm': points,
        'predicted_points_mm': np.column_stack((measured_x, predicted_z)),
        'path_points_mm': np.column_stack((path_x, spline(path_x))),
        'residuals_z_mm': all_residuals,
        'outlier_mask': outlier_mask,
        'fit_quality': {
            'rmse_mm': float(np.sqrt(np.mean(residuals ** 2))),
            'max_absolute_error_mm': float(np.max(np.abs(residuals))),
            'mean_error_mm': float(np.mean(residuals)),
        },
        'smoothing_tolerance_mm': float(tolerance),
        'section_x_bounds_mm': x.copy(),
        'transition_points_mm': np.column_stack((x[1:-1], fitted_z[1:-1])),
        'sections': sections,
        'spline': spline,
    }
