
import cv2
import numpy as np


def extract_blade_edge(image, edges, brown_background=False):
    # Convert image to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Select the background color; preserve green mode for existing photos.
    if brown_background:
        lower_background = np.array([5, 35, 25])
        upper_background = np.array([30, 220, 255])
    else:
        lower_background = np.array([35, 40, 30])
        upper_background = np.array([90, 255, 255])

    background_mask = cv2.inRange(hsv, lower_background, upper_background)

    # Find Canny edges near the selected background
    kernel = np.ones((5, 5), np.uint8)
    expanded_background = cv2.dilate(
        background_mask, kernel, iterations=1
    )

    candidates = cv2.bitwise_and(
        edges, expanded_background
    )

    # Create output image
    filtered = np.zeros_like(edges)

    # Check pixels above and below each candidate
    sample_distance = 6

    ys, xs = np.where(candidates > 0)

    height, width = edges.shape

    for x, y in zip(xs, ys):
        if (
            y < sample_distance
            or y >= height - sample_distance
        ):
            continue

        # Is the pixel above background?
        above_background = (
            background_mask[y - sample_distance, x] > 0
        )

        # Is the pixel below background?
        below_background = (
            background_mask[y + sample_distance, x] > 0
        )

        # Keep edges where metal is above
        # and selected background is below
        if not above_background and below_background:
            filtered[y, x] = 255

    return filtered

