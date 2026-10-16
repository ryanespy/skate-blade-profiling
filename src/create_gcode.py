import numpy as np


def create_gcode(
    profile_geometry,
    cutting_depth=1.0,
    machine_origin=(0, 0),
    axis_mapping=(1, 2),
    tool_compensation=0.0,
    feed_rate=300.0,
    plunge_rate=100.0,
    clearance_height=5.0,
    pass_depth=0.25
):
    """
    Generate absolute millimeter G-code from validated profile geometry.

    The profile maps to machine XY. Z=0 is the assumed stock surface and
    negative Z is cutting depth. axis_mapping contains signed axis numbers:
    (1, 2) preserves XY; (2, -1) maps profile X to Y and profile height to -X.
    This is a planar preview, not a grinding-wheel compensated trajectory.
    """
    # STEP 1: Validate geometry and movement settings.
    if not isinstance(profile_geometry, dict) or not profile_geometry.get("valid", False):
        raise ValueError("G-code requires a validated profile geometry dictionary.")
    points = np.array(profile_geometry["profile_points_mm"], dtype=float, copy=True)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or not np.all(np.isfinite(points))):
        raise ValueError("Provide at least two finite profile points in millimeters.")
    settings = np.array([cutting_depth, feed_rate, plunge_rate, clearance_height, pass_depth])
    if not np.all(np.isfinite(settings)) or np.any(settings <= 0):
        raise ValueError("Depths, clearance and feed rates must be positive and finite.")
    origin = np.asarray(machine_origin, dtype=float)
    if origin.shape != (2,) or not np.all(np.isfinite(origin)):
        raise ValueError("machine_origin must contain two finite millimeter coordinates.")
    mapping = np.asarray(axis_mapping)
    if mapping.shape != (2,) or set(abs(value) for value in mapping) != {1, 2}:
        raise ValueError("axis_mapping must assign each XY axis once using signed 1 and 2.")
    if not np.isfinite(tool_compensation) or tool_compensation != 0:
        raise ValueError("Tool compensation requires a separate tool-center geometry model.")

    # STEP 2: Map blade coordinates, then add the machine origin.
    machine_points = np.empty_like(points)
    for source_axis, destination_axis in enumerate(mapping):
        machine_points[:, int(abs(destination_axis)) - 1] = (
            points[:, source_axis] * np.sign(destination_axis)
        )
    machine_points += origin

    # STEP 3: Set units, absolute positioning and initial clearance.
    lines = [
        "; Planar profile preview: XY contour, Z depth below stock surface",
        "; Tool-center compensation and material-removal target are not implemented",
        "G21",
        "G90",
        "G17",
        "G94",
        f"G0 Z{clearance_height:.6f}",
    ]

    # STEP 4: Follow the contour in progressively deeper passes.
    pass_count = int(np.ceil(cutting_depth / pass_depth))
    start_x, start_y = machine_points[0]
    for pass_number in range(1, pass_count + 1):
        depth = min(pass_number * pass_depth, cutting_depth)
        lines.append(f"; Pass {pass_number} of {pass_count}")
        lines.append(f"G0 X{start_x:.6f} Y{start_y:.6f}")
        lines.append(f"G1 Z{-depth:.6f} F{plunge_rate:.6f}")
        for x, y in machine_points[1:]:
            lines.append(f"G1 X{x:.6f} Y{y:.6f} F{feed_rate:.6f}")
        lines.append(f"G0 Z{clearance_height:.6f}")

    # STEP 5: End the program with the tool retracted.
    lines.extend(["M5", "M2"])
    return "\n".join(lines) + "\n"
