
import numpy as np

def generate_gcode(points, feed_rate=100, filename="blade_profile.gcode", *, end_program=True):
    """
    Convert an Nx2 NumPy array of (X, Z) coordinates
    in millimeters into GRBL-compatible G-code.

    feed_rate: path speed in mm/min
    """

    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Expected an Nx2 array of (X, Z) coordinates")

    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Need at least 2 finite coordinate points")

    if feed_rate <= 0:
        raise ValueError("Feed rate must be positive")

    gcode = [
        "G21",               # Use millimeters
        "G90",               # Absolute positioning
        "G94",               # Feed rate in mm/min
        f"F{feed_rate:.3f}"
    ]

    for x, z in points:
        gcode.append(f"G1 X{x:.4f} Z{z:.4f}")

    if end_program:
        gcode.append("M2")   # Only end the program after the final subpath.

    with open(filename, "w") as file:
        file.write("\n".join(gcode) + "\n")

    return gcode
