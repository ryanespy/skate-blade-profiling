import numpy as np


def prepare_raw_points(raw_points_mm, sharpening_region_mm=None, noise_floor_mm=0.05):
    """
    Preserve measurements, flag isolated spikes and center fitting points.

    The configurable noise floor describes tracing noise, not calibration
    accuracy. A supplied sharpening region is an (X_min, X_max) pair in mm.

    Arguments:
    - raw_points_mm: Nx2 array of (X, Z) coordinates in mm
    - sharpening_region_mm: optional (X_min, X_max) pair in mm
    - noise_floor_mm: minimum expected tracing noise in mm

    Returns:
    - Dictionary containing:
        - original_points_mm: Nx2 array of raw points
        - fitting_points_mm: Mx2 array of points used for fitting
        - normalized_points_mm: Mx2 array of points centered at origin
        - normalization_origin_mm: 2-element array of the origin used for centering
        - fitting_mask: boolean array indicating which points are used for fitting
        - suspected_outlier_mask: boolean array indicating isolated spikes
        - review_mask: boolean array indicating points that may need review
        - tracing_noise_mm: estimated tracing noise in mm
        - sharpening_region_mm: (X_min, X_max) pair in mm
        - sharpening_region_confirmed: boolean indicating if the region was supplied
    """
    # ensure all the points are clean
    points = np.array(raw_points_mm, dtype=float, copy=True)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 5
            or not np.all(np.isfinite(points))):
        raise ValueError("Provide at least five finite (X, Z) points.")
    if np.any(np.diff(points[:, 0]) <= 0):
        raise ValueError("X coordinates must be strictly increasing.")
    if not np.isfinite(noise_floor_mm) or noise_floor_mm <= 0:
        raise ValueError("noise_floor_mm must be positive and finite.")

    # this is going to flag spikes in the Z direction
    x, z = points.T
    # halfway_point_X is the relative position of the middle point between its neighbors
    halfway_point_X = (x[1:-1] - x[:-2]) / (x[2:] - x[:-2])
    
    # predict the middle point based on its neighbors and the halfway_point_X
    # this is different from halfway_point_X because it accounts for the slope between the neighbors
    predicted_Z = z[:-2] + halfway_point_X * (z[2:] - z[:-2])
    
    # residual is difference between predicted Z and actual Z for the middle points
    residual = z[1:-1] - predicted_Z
    
    # calculate the median and use it to estimate tracing noise
    residual_median = np.median(residual)

    noise_factor = np.sqrt(1 + (1 - halfway_point_X) ** 2 + halfway_point_X ** 2)
    
    tracing_noise_mm = max(noise_floor_mm, 1.4826 * np.median(
        np.abs(residual - residual_median) / noise_factor))
    suspicious = np.zeros(len(points), dtype=bool)
    suspicious[1:-1] = np.abs(residual - residual_median) > 6 * tracing_noise_mm * noise_factor
    # strength is the absolute difference between the residual and the median, used to identify isolated spikes
    strength = np.zeros(len(points))
    strength[1:-1] = np.abs(residual - residual_median)
    isolated = np.zeros(len(points), dtype=bool)

    # Keep longer deviations. A single spike dominates its neighbors' residuals
    for i in range(1, len(points) - 1):
        isolated[i] = (suspicious[i]
                       and (z[i] - z[i - 1]) * (z[i + 1] - z[i]) < 0
                       and strength[i] > 1.5 * max(strength[i - 1], strength[i + 1]))
    region = np.array((x[0], x[-1]) if sharpening_region_mm is None
                      else sharpening_region_mm, dtype=float)
    if (region.shape != (2,) or not np.all(np.isfinite(region))
            or not x[0] <= region[0] < region[1] <= x[-1]):
        raise ValueError("Sharpening limits must lie within the measured X span.")

    fitting_mask = (x >= region[0]) & (x <= region[1]) & ~isolated
    if np.count_nonzero(fitting_mask) < 5:
        raise ValueError("At least five fitting points must remain in the region.")
    fitting_points = points[fitting_mask].copy()
    origin = fitting_points.mean(axis=0)
    return {
        "original_points_mm": points,
        "fitting_points_mm": fitting_points,
        "normalized_points_mm": fitting_points - origin,
        "normalization_origin_mm": origin,
        "fitting_mask": fitting_mask,
        "suspected_outlier_mask": isolated,
        "review_mask": suspicious,
        "tracing_noise_mm": tracing_noise_mm,
        "sharpening_region_mm": tuple(region),
        "sharpening_region_confirmed": sharpening_region_mm is not None,
    }
