import cv2
import matplotlib.pyplot as plt
import numpy as np

QUARTER_DIAMETER_MM = 24.26


def _fit_circle(points):
    """Least-squares circle fit with centered coordinates for stability."""
    origin = points.mean(axis=0)
    xy = points - origin
    matrix = np.column_stack((2 * xy, np.ones(len(xy))))
    solution, _, rank, _ = np.linalg.lstsq(matrix, (xy ** 2).sum(axis=1), rcond=None)
    radius_squared = solution[2] + np.dot(solution[:2], solution[:2])
    if rank < 3 or radius_squared <= 0:
        return None
    return origin + solution[:2], np.sqrt(radius_squared)


def _robust_circle(points):
    """RANSAC samples circles, rejects outliers, then refits the consensus."""
    if len(points) > 600:
        points = points[np.linspace(0, len(points) - 1, 600).astype(int)]
    rng = np.random.default_rng(0)
    best_inliers = None
    best_count = 0
    for _ in range(250):
        circle = _fit_circle(points[rng.choice(len(points), 3, replace=False)])
        if circle is None:
            continue
        center, radius = circle
        if radius < 10:
            continue
        errors = np.abs(np.linalg.norm(points - center, axis=1) - radius)
        inliers = errors <= max(2.0, 0.025 * radius)
        count = np.count_nonzero(inliers)
        if count > best_count:
            best_count, best_inliers = count, inliers
    if best_inliers is None or best_count < 20:
        return None
    for _ in range(3):
        circle = _fit_circle(points[best_inliers])
        if circle is None:
            return None
        center, radius = circle
        errors = np.abs(np.linalg.norm(points - center, axis=1) - radius)
        best_inliers = errors <= max(2.0, 0.025 * radius)
        if np.count_nonzero(best_inliers) < 20:
            return None
    circle = _fit_circle(points[best_inliers])
    if circle is None:
        return None
    center, radius = circle
    errors = np.abs(np.linalg.norm(points - center, axis=1) - radius)
    inliers = errors <= max(2.0, 0.025 * radius)
    offsets = points[inliers] - center
    angles = np.mod(np.arctan2(offsets[:, 1], offsets[:, 0]), 2 * np.pi)
    coverage = len(np.unique((angles * 36 / (2 * np.pi)).astype(int))) / 36
    fraction = np.mean(inliers)
    if fraction < 0.80 or coverage < 0.90:
        return None
    return center, radius, fraction, coverage


def _find_quarter_circle(cropped):
    """Find neutral metal with a filled, well-supported circular boundary."""
    hsv = cv2.cvtColor(cropped, cv2.COLOR_BGR2HSV)
    # Neutral metal has low saturation; suppress green mat, yellow grid and shadows.
    mask = cv2.inRange(hsv, (0, 0, 45), (179, 65, 255))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    height, width = cropped.shape[:2]
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 250 or len(contour) < 30:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue
        if min(w, h) / max(w, h) < 0.80:
            continue
        circle = _robust_circle(contour[:, 0].astype(float))
        if circle is None:
            continue
        center, radius, fraction, coverage = circle
        if radius < 10 or 2 * radius > min(width, height):
            continue
        fill = area / (np.pi * radius ** 2)
        if not 0.85 <= fill <= 1.12:
            continue
        score = fraction + coverage - abs(1 - fill)
        candidates.append((score, center, radius))
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    if not candidates:
        return None
    # Similar candidates are ambiguous: do not guess which object is the quarter.
    if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.10:
        return None
    _, center, radius = candidates[0]
    return float(center[0]), float(center[1]), float(radius)


def detect_quarter(image, roi=None, visualize=True):
    """Return mm/pixel, or None when no confident quarter boundary is found.

    Search the top-left quadrant by default, or an explicit (x1, y1, x2, y2)
    ROI. Color separation assumes neutral metal against a colored background.
    """
    height, width = image.shape[:2]
    if roi is None:
        x1, y1, x2, y2 = 0, 0, width // 2, height // 2
    else:
        x1, y1, x2, y2 = map(int, roi)
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
    if x2 <= x1 or y2 <= y1:
        return None
    circle = _find_quarter_circle(image[y1:y2, x1:x2])
    if circle is None:
        return None
    cx, cy, radius = circle
    if visualize:
        preview = image.copy()
        center = (int(round(cx + x1)), int(round(cy + y1)))
        cv2.circle(preview, center, int(round(radius)), (0, 0, 255),
                   thickness=2, lineType=cv2.LINE_AA)
        fig, ax = plt.subplots()
        ax.imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
        ax.set_title("Detected Quarter")
        ax.axis("off")
        fig.tight_layout()
        plt.show()
    return float(QUARTER_DIAMETER_MM / (2 * radius))
