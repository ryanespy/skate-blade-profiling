import cv2
import numpy as np

def detect_edges(image, blade_region=(0.70, 0.82)):
    '''
    Detect edges in the image using Canny edge detection and filter to focus on the lower blade region.

    Args:
        image (numpy.ndarray): Input image in BGR format.
    
    Returns:
        numpy.ndarray: Binary image with detected edges in the lower blade region.
    '''
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detect edges
    edges = cv2.Canny(blurred, 50, 150)

    # Get image dimensions
    height, width = edges.shape

    # Create a black mask with the same dimensions
    mask = np.zeros_like(edges)

    # HARDCODED; will need to update
    # Focus on the lower blade region
    y_start = int(height * blade_region[0])
    y_end = int(height * blade_region[1])

    # Make the region of interest white
    mask[y_start:y_end, :] = 255

    # Keep only edges inside our region
    filtered_edges = cv2.bitwise_and(edges, mask)

    return filtered_edges
