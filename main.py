from pathlib import Path
import csv
import os

RADIUS_FLEXIBLE = True
RADIUS_TOLERANCE = 0.1  # Fraction from 0.01 to 0.99; 0.05 allows +/-5%.

# These small fits do not benefit from a BLAS worker pool. Set this before
# OpenCV/NumPy/SciPy load so thread buffers do not exhaust laptop memory.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.detection import detect_edges
from src.edge_extraction import extract_blade_edge
from src.visualization import show_detection
from src.profile_mapping import trace_blade_path
from src.calibration import detect_quarter
from src.profile_path import fit_blade_profile
from src.create_gcode import create_gcode
from src.gcode_preview import simulate_gcode
from src.clean_data import prepare_raw_points
from src.profile_mapping_no_cv import fit_blade_profile as fit_probed_profile


def load_probe_csv(path, *, input_in_inches=False):
    """Load every measurement and return mm; the flag sets both input units.

    Accept x,z or unit-labelled headers. Existing x_mm,z_mm headers are also
    accepted in inch mode; input_in_inches takes precedence over header labels.
    """
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        unit_keys = ("x_in", "z_in") if input_in_inches else ("x_mm", "z_mm")
        keys = next((pair for pair in (unit_keys, ("x", "z"), ("x_mm", "z_mm"))
                     if set(pair) <= columns.keys()), unit_keys)
        if not set(keys) <= columns.keys():
            raise ValueError(f"{path}: expected {','.join(unit_keys)} or x,z column headers.")
        points = []
        for row in reader:
            try:
                points.append([float(row[columns[key]]) for key in keys])
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}: invalid coordinates near line {reader.line_num}.") from exc
    points = np.asarray(points, dtype=float)
    if input_in_inches:
        points *= 25.4
    if (points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points))
            or np.any(np.diff(points[:, 0]) <= 0)):
        raise ValueError(f"{path}: provide finite points with strictly increasing X.")
    return points


def plot_probe_fit(points, result):
    """Show the fitted sections and the errors that determine acceptance."""
    fig, (ax, error_ax) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})
    ax.scatter(points[:, 0], points[:, 1], s=10, color="black", label="Measured points")
    if "centers_mm" in result:
        bounds = result["section_x_bounds_mm"]
        for i, (radius, center) in enumerate(zip(result["radii_mm"], result["centers_mm"])):
            x = np.linspace(bounds[i], bounds[i + 1], 300)
            z = center[1] - result["curvature_direction"] * np.sqrt(
                np.maximum(radius ** 2 - (x - center[0]) ** 2, 0))
            ax.plot(x, z, linewidth=2, label=f"Arc {i + 1}: R={radius:g} mm")
        for i, ((x, z), interval) in enumerate(zip(
                result["transition_points_mm"], result["transition_intervals_mm"])):
            ax.plot(x, z, "rx", markersize=9, label="Transitions" if i == 0 else None)
            ax.axvspan(*interval, color="red", alpha=0.12)
        error_ax.plot(points[:, 0], result["residuals_z_mm"])
    error_ax.axhline(0, color="black", linewidth=0.7)
    error_limit = result.get("acceptance_limits", {}).get("max_error_mm", 0.1)
    for limit in (-error_limit, error_limit):
        error_ax.axhline(limit, color="red", linestyle="--")
    ax.set(title=f"Pattern 99: {result['status']}", ylabel="Z (mm)")
    ax.legend()
    error_ax.set(xlabel="X (mm)", ylabel="Measured − fit Z (mm)")
    for axis in (ax, error_ax):
        axis.grid(alpha=0.25)
    fig.tight_layout()
    plt.show()

def main():

    # note that these are the radii in inches
    blade_types = {"Pattern 99": (12, 27, 96),
                   "Coronation ACE": (12, 27, 63),
                   "Phantom Curves": (17, 63),
                   "Gold Seal Curves": (12, 96),
                   "MK Professional": (12, 63),}
    BLADE_PROFILE = blade_types["Pattern 99"]

    # CSV TEST SETTINGS: change this path to select your measurement.
    project_dir = Path(__file__).resolve().parent
    csv_path = project_dir / "data" / "Real skate data 3.csv"
    input_in_inches = True  # False for mm CSVs; True converts both X and Z to mm.
    probe_sigma_mm = 0.005  # Test assumption; replace with calibrated one-sigma uncertainty.
    transition_tolerance_mm = 1.0
    surface_points_confirmed = True  # True only for surface/tip-compensated coordinates.

    points = load_probe_csv(csv_path, input_in_inches=input_in_inches)
    # The blade specification is in inches; loaded points and fitter inputs are mm.
    result = fit_probed_profile(
        points, np.asarray(BLADE_PROFILE) * 25.4,
        measurement_uncertainty_mm=probe_sigma_mm,
        max_transition_uncertainty_mm=transition_tolerance_mm,
        surface_points_confirmed=surface_points_confirmed,
        radius_flexible=RADIUS_FLEXIBLE,
        radius_tolerance=RADIUS_TOLERANCE,
    )
    print(f"\nCSV: {csv_path}")
    print(f"CSV input units: {'inches (converted to mm)' if input_in_inches else 'mm'}")
    print(f"Probe sigma: {probe_sigma_mm:g} mm (configured assumption)")
    print(f"Status: {result['status']}; accurate: {result['accurate']}; confident: {result['confident']}")
    print(f"Potentially uploadable (geometry only): {result['potentially_uploadable']}")
    for reason in result["reasons"]:
        print(f"  - {reason}")
    if "fit_quality" in result:
        quality = result["fit_quality"]
        print(f"RMSE: {quality['rmse_mm']:.5f} mm; maximum error: {quality['max_absolute_error_mm']:.5f} mm")
        print(f"Maximum error + probe allowance: {quality['max_error_with_probe_allowance_mm']:.5f} mm (limit {result['acceptance_limits']['max_error_mm']:g} mm)")
        for i, (point, interval) in enumerate(zip(
                result["transition_points_mm"], result["transition_intervals_mm"]), start=1):
            print(f"Transition {i}: X={point[0]:.3f}, Z={point[1]:.3f} mm; X interval {interval}")
    plot_probe_fit(points, result)

    '''
    CV CODE BELOW UNCOMMENT THIS IF NEEDED
    '''

    # # True for brown cardboard; False for the green cutting mat.
    # brown_background = False

    # # load the image
    # image = cv2.imread(str(Path(__file__).resolve().parent / "data" / "figure_skate_1.jpeg")) 
    # # image = cv2.imread("data/figure_skate_5.jpg")
    # # image = cv2.imread("data/beat_up_skate_1.jpeg") 
    # # image = cv2.imread("data/beat_up_skate_2.jpeg")

    # if image is None:
    #     raise FileNotFoundError("Image not found. Please check the path.")

    # # detect the edges in the image
    # blade_region = (0.55, 0.82) if brown_background else (0.70, 0.82)
    # edges = detect_edges(image, blade_region=blade_region)

    # # filter out noise to identify the edges and focus on the blade region
    # blade_edges = extract_blade_edge(image, edges, brown_background=brown_background)

    # # Initial dynamic programming parameters
    # max_gap = 40
    # gap_increment = 20
    # max_allowed_gap = 200

    # while max_gap <= max_allowed_gap:

    #     print(f"\nRunning DP with max_gap = {max_gap}")

    #     # Reconstruct profile using current gap setting
    #     profile = trace_blade_path(
    #         blade_edges,
    #         max_gap=max_gap,
    #         toe_pick_removal=True
    #     )

    #     # Display result for the user
    #     show_detection(image, blade_edges, profile)

    #     # Ask the user to evaluate the result
    #     response = input(
    #         "\nIs this blade profile accurate? (y/n/q): "
    #     ).strip().lower()

    #     if response == "y":
    #         print(f"Profile accepted at max_gap = {max_gap}")
    #         break

    #     elif response == "n":
    #         max_gap += gap_increment
    #         print(f"Retrying with max_gap = {max_gap}")

    #     elif response == "q":
    #         print("Profile mapping cancelled.")
    #         return

    #     else:
    #         print("Invalid response. Please enter y, n, or q.")
    #         continue

    # else:
    #     print("Maximum gap reached without an accepted profile.")
    #     return

    # if len(profile) < 2:
    #     print("At least two profile points are required to create a tool path.")
    #     return
    
    # # Detect the quarter for image calibration.
    # mm_per_pixel = detect_quarter(image)
    # # returns mm per pixel, which can be used to scale our measurements

    # if mm_per_pixel is None:
    #     print("Calibration failed. Check quarter detection.")
    #     return

    # # Horizontal length (X-axis)
    # horizontal_length_px = profile[-1, 0] - profile[0, 0]
    # horizontal_length_mm = horizontal_length_px * mm_per_pixel

    # # Arc length along the blade's bottom profile
    # differences = np.diff(profile, axis=0)
    # segment_lengths_px = np.linalg.norm(differences, axis=1)
    # arc_length_px = np.sum(segment_lengths_px)
    # arc_length_mm = arc_length_px * mm_per_pixel

    # print(f"Horizontal blade length: {horizontal_length_mm:.2f} mm")
    # print(f"Blade arc length: {arc_length_mm:.2f} mm")

    # cm_to_mm = 10.0
    # print(f"Horizontal blade length: {horizontal_length_mm / cm_to_mm:.2f} cm")
    # print(f"Blade arc length: {arc_length_mm / cm_to_mm:.2f} cm")


    # # Isolate the raw blade geometry as an Nx2 floating-point array in mm.
    # # Start at (0, 0) with X rightward and Y upward; preserve pixel profile
    # raw_path = (profile.astype(float) - profile[0]) * mm_per_pixel
    # raw_path[:, 1] *= -1

    # # clean data
    # clean_data_dict = prepare_raw_points(raw_path, sharpening_region_mm=None, noise_floor_mm=0.1)

    # # Fit the cleaned blade geometry before generating any movements
    # # Temporary override: change 0.01 back to 0.05 to restore the 5% limit.
    # minimum_section_fraction = 0.03
    # prof_path = fit_blade_profile(
    #     clean_data_dict,
    #     BLADE_PROFILE,
    #     show_progress=True,
    #     minimum_section_fraction=minimum_section_fraction
    # )

    # # Draw the best-fit arcs on the original image, even if validation rejects it.
    # # Blade-local mm -> image pixels reverses the conversion used for raw_path.
    # if "centers_mm" in prof_path:
    #     annotated_image = image.copy()
    #     colors = [(0, 0, 255), (0, 200, 0), (255, 0, 0)]  # OpenCV BGR
    #     color_names = ["red", "green", "blue"]
    #     bounds = prof_path["section_x_bounds_mm"]
    #     for i, radius in enumerate(prof_path["radii_mm"]):
    #         center_x, center_z = prof_path["centers_mm"][i]
    #         arc_x = np.linspace(bounds[i], bounds[i + 1], 300)
    #         arc_z = center_z - prof_path["curvature_direction"] * np.sqrt(
    #             np.maximum(radius ** 2 - (arc_x - center_x) ** 2, 0)
    #         )
    #         pixel_x = arc_x / mm_per_pixel + profile[0, 0]
    #         pixel_y = -arc_z / mm_per_pixel + profile[0, 1]
    #         pixel_points = np.rint(np.column_stack((pixel_x, pixel_y))).astype(np.int32)
    #         cv2.polylines(annotated_image, [pixel_points], False, colors[i], 4, cv2.LINE_AA)
    #         label = f"Arc {i + 1}: {BLADE_PROFILE[i]} in ({color_names[i]})"
    #         cv2.putText(annotated_image, label, (30, 60 + i * 50),
    #                     cv2.FONT_HERSHEY_SIMPLEX, 1.2, colors[i], 3, cv2.LINE_AA)

    #     # cv2.putText(annotated_image, f"Fit: {prof_path['status']}", (30, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
    #     preview_path = Path(__file__).resolve().parent / "output" / "fitted_arcs.png"
    #     preview_path.parent.mkdir(parents=True, exist_ok=True)
    #     if not cv2.imwrite(str(preview_path), annotated_image):
    #         raise OSError(f"Could not save arc overlay to {preview_path}")
    #     print(f"Arc overlay saved to {preview_path}")
    #     plt.figure(figsize=(14, 8))
    #     plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
    #     plt.title(f"Fitted arcs: {prof_path['status']} (red, green, blue: toe to heel)")
    #     plt.axis("off")
    #     plt.tight_layout()
    #     plt.show()

    # if not prof_path["valid"]:
    #     print("Profile fit rejected: " + "; ".join(prof_path["reasons"]))
    #     return

    # # Generate an XY preview with Z used as a separate cutting-depth axis
    # gcode = create_gcode(prof_path, cutting_depth=1.0)
    # output_path = Path(__file__).resolve().parent / "output" / "blade_profile.gcode"
    # output_path.parent.mkdir(parents=True, exist_ok=True)
    # output_path.write_text(gcode)
    # print(f"G-code saved to {output_path}")
    # simulate_gcode(gcode)


if __name__ == "__main__":
    main()
