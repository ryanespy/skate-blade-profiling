
import cv2
import numpy as np


def extract_blade_edge(image, edges,):
    # Convert image to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_green = np.array([35, 40, 30])
    upper_green = np.array([90, 255, 255])

    # Identify green cutting mat
    green_mask = cv2.inRange(
        hsv, lower_green, upper_green
    )

    # Find Canny edges near green
    kernel = np.ones((5, 5), np.uint8)
    expanded_green = cv2.dilate(
        green_mask, kernel, iterations=1
    )

    candidates = cv2.bitwise_and(
        edges, expanded_green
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

        # Is the pixel above green?
        above_green = (
            green_mask[y - sample_distance, x] > 0
        )

        # Is the pixel below green?
        below_green = (
            green_mask[y + sample_distance, x] > 0
        )

        # Keep edges where metal is above
        # and green background is below
        if not above_green and below_green:
            filtered[y, x] = 255

    return filtered

