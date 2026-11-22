
import cv2
import numpy as np


def group_candidates(y_values, max_gap=2):
    """
    Merge vertically adjacent edge pixels into one candidate.
    """
    if len(y_values) == 0:
        return []

    groups = [[int(y_values[0])]]

    for y in y_values[1:]:
        y = int(y)

        if y - groups[-1][-1] <= max_gap:
            groups[-1].append(y)
        else:
            groups.append([y])

    return [int(np.median(group)) for group in groups]


def calculate_density(edge_image, x_window=50, y_window=25):
    """
    Measure horizontal edge continuity.

    A candidate scores higher when neighboring image columns
    contain edge pixels at approximately the same height.
    """
    binary = (edge_image > 0).astype(np.uint8)

    # Allow a small amount of vertical variation.
    kernel = np.ones((y_window, 1), dtype=np.uint8)
    nearby_edges = cv2.dilate(binary, kernel)

    # Calculate the fraction of nearby columns with edge support.
    density = cv2.boxFilter(
        nearby_edges.astype(np.float32),
        ddepth=-1,
        ksize=(x_window, 1),
        normalize=True
    )

    return density


# TOE PICK MODIFICATIONS
def remove_toe_pick_region(path):
    """Remove only the left-hand toe pick, retaining curved blade sections.

    Choose the first approximately linear downward run in image coordinates
    (Y increases downward). Small errors and gradual curvature are allowed.
    """
    if len(path) < 30 or path[-1, 0] <= path[0, 0]:
        print("Toe removal skipped: insufficient path data.")
        return path

    # Search near the toe using short windows spanning 4% of the blade length.
    x = path[:, 0].astype(float)
    span = x[-1] - x[0]
    window_width = 0.04 * span
    search_end = x[0] + 0.25 * span
    error_tolerance = max(2.0, 0.0015 * span)

    for start_index in range(len(path) - 30):
        if x[start_index] > search_end:
            break
        end_index = int(np.searchsorted(x, x[start_index] + window_width))
        if end_index >= len(path):
            break
        section = path[start_index:end_index + 1].astype(float)
        # TOE PICK MODIFICATIONS
        # A gap near the toe can bridge the pick to the blade and falsely look
        # smooth. Require supported continuity throughout the starting window.
        maximum_start_gap = max(3.0, 0.005 * span)
        if len(section) < 10 or np.max(np.diff(section[:, 0])) > maximum_start_gap:
            continue

        # Fit a local line, allowing pixel noise instead of testing curvature.
        local_x = section[:, 0] - section[0, 0]
        slope, intercept = np.polyfit(local_x, section[:, 1], 1)
        errors = np.abs(section[:, 1] - (slope * local_x + intercept))
        if slope <= 0.01 or np.percentile(errors, 90) > error_tolerance:
            continue

        # TOE PICK MODIFICATIONS
        # The start itself must slope downward. A good whole-window fit can
        # otherwise hide the final pick rising into the blade at its beginning.
        # TOE PICK MODIFICATIONS
        # Confirm downward travel over 2% of the blade, not just a short dip.
        prefix_end = int(np.searchsorted(local_x, 0.02 * span, side="right"))
        if prefix_end < 5:
            continue
        prefix_slope = np.polyfit(
            local_x[:prefix_end], section[:prefix_end, 1], 1
        )[0]
        if prefix_slope <= 0.08:
            continue
        # Both halves must progress downward; a flat ledge behind the pick
        # should not count as the start of the blade.
        midpoint = prefix_end // 2
        half_slopes = [
            np.polyfit(local_x[:midpoint], section[:midpoint, 1], 1)[0],
            np.polyfit(local_x[midpoint:prefix_end], section[midpoint:prefix_end, 1], 1)[0],
        ]
        if min(half_slopes) <= 0.05:
            continue
        # Reject a start before a later dip: that still includes the pick's
        # upward-facing edge. Permit one pixel of tracing error.
        if np.min(section[:, 1]) < section[0, 1] - 1.0:
            continue

        # Check coarse progress so individual noisy pixels do not delay the cut.
        sample_x = np.linspace(section[0, 0], section[-1, 0], 9)
        sample_y = np.interp(sample_x, section[:, 0], section[:, 1])
        if np.count_nonzero(np.diff(sample_y) >= -1.0) < 7:
            continue

        # Start after the final bottom of the pick-to-blade reversal, including
        # a short flat valley, rather than retaining its rising approach.
        prefix_y = section[:prefix_end, 1]
        valley_end = np.flatnonzero(prefix_y == np.min(prefix_y))[-1]
        start_index += int(valley_end)
        # TOE PICK MODIFICATIONS
        # Continuity replaces the arbitrary clearance margin; preserve the
        # first supported blade points rather than removing extra blade length.
        if len(path) - start_index < 30:
            continue
        print(f"Toe region excluded before image X = {path[start_index, 0]} pixels.")
        return path[start_index:].copy()

    print("Toe removal skipped: no smooth downward blade section found.")
    return path
# TOE PICK MODIFICATIONS END


def trace_blade_path(
    edge_image,
    max_gap=40,
    density_weight=4.0,
    jump_weight=0.6,
    gap_weight=0.28,
    coverage_weight=0.12,
    # TOE PICK MODIFICATIONS
    toe_pick_removal=True
) -> np.ndarray:
    """
    Use dynamic programming to find the most likely blade profile.

    Rewards:
        - Horizontally continuous edge detections
        - Longer paths across the blade

    Penalties:
        - Sudden vertical jumps
        - Large gaps between candidate points

    Returns:
        Nx2 array containing selected (x, y) pixel coordinates.
    """
    height, width = edge_image.shape

    # Calculate edge support before running DP.
    density_map = calculate_density(edge_image)

    candidate_columns = []
    valid_x = []

    # Find candidate points in each image column.
    for x in range(width):
        ys = np.where(edge_image[:, x] > 0)[0]
        candidates = group_candidates(ys)

        if candidates:
            candidate_columns.append(np.array(candidates))
            valid_x.append(x)

    if not valid_x:
        return np.empty((0, 2), dtype=int)

    scores = []
    previous = []

    # Process candidate columns from left to right.
    for i, x in enumerate(valid_x):
        candidates = candidate_columns[i]

        current_scores = np.full(len(candidates), -np.inf)
        current_previous = [None] * len(candidates)

        for j, y in enumerate(candidates):

            # Reward strong horizontal edge support.
            local_score = (
                1.0 + density_weight * density_map[y, x]
            )

            # Allow a new path to start at this point.
            best_score = local_score
            best_predecessor = None

            # Examine earlier candidate columns within max_gap.
            for prev_i in range(i - 1, -1, -1):
                prev_x = valid_x[prev_i]
                dx = x - prev_x

                if dx > max_gap:
                    break

                prev_candidates = candidate_columns[prev_i]

                # Calculate vertical distances to previous points.
                dy = np.abs(prev_candidates - y)

                # Limit vertical movement across gaps.
                allowed_jump = min(2 * dx, 4 + 0.35 * dx)
                valid = dy <= allowed_jump

                if not np.any(valid):
                    continue

                # Reward horizontal progress, while penalizing
                # unsupported gaps and vertical movement.
                transition_scores = (
                    scores[prev_i]
                    + local_score
                    + coverage_weight * dx
                    - jump_weight * dy
                    - gap_weight * (dx - 1)
                )

                transition_scores = np.where(
                    valid,
                    transition_scores,
                    -np.inf
                )

                k = int(np.argmax(transition_scores))
                candidate_score = transition_scores[k]

                if candidate_score > best_score:
                    best_score = candidate_score
                    best_predecessor = (prev_i, k)

            current_scores[j] = best_score
            current_previous[j] = best_predecessor

        scores.append(current_scores)
        previous.append(current_previous)

    # Find the best endpoint anywhere in the image.
    best_score = -np.inf
    best_location = None

    for i, column_scores in enumerate(scores):
        j = int(np.argmax(column_scores))

        if column_scores[j] > best_score:
            best_score = column_scores[j]
            best_location = (i, j)

    # Backtrack to reconstruct the selected path.
    path = []
    location = best_location

    while location is not None:
        i, j = location

        path.append([
            valid_x[i],
            candidate_columns[i][j]
        ])

        location = previous[i][j]

    path.reverse()

    # TOE PICK MODIFICATIONS
    path = np.asarray(path, dtype=int)
    if toe_pick_removal:
        path = remove_toe_pick_region(path)
    return path
    # TOE PICK MODIFICATIONS END
