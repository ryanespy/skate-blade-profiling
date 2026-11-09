from pathlib import Path
import csv
import os

# These small fits do not benefit from a BLAS worker pool. Set this before
# NumPy/SciPy load so thread buffers do not exhaust laptop memory.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import matplotlib.pyplot as plt

from src.line_smoothing import fit_blade_profile
from src.spline_to_gcode import generate_gcode
from experiments.motor_control import send_gcode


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
    """Plot the smoothed spline and vertical Z residuals in mm."""
    fig, (ax, error_ax) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]})
    ax.scatter(points[:, 0], points[:, 1], s=10, color="black", label="Measured points")
    path = result['path_points_mm']
    ax.plot(path[:, 0], path[:, 1], linewidth=2, label='Smoothed cubic spline')
    error_ax.plot(points[:, 0], result['residuals_z_mm'])
    tolerance = result['smoothing_tolerance_mm']
    for limit in (-tolerance, tolerance):
        error_ax.axhline(limit, color='red', linestyle='--',
                         label=f'+/-{tolerance:g} mm tolerance' if limit == tolerance else None)
    error_ax.axhline(0, color='black', linewidth=0.7)
    ax.set(title=f"Smoothed path: RMSE={result['fit_quality']['rmse_mm']:.5f} mm",
           ylabel='Z (mm)')
    ax.legend()
    error_ax.legend()
    error_ax.set(xlabel='X (mm)', ylabel='Measured - fit Z (mm)')
    for axis in (ax, error_ax):
        axis.grid(alpha=0.25)
    fig.tight_layout()
    plt.show()


def main():
    # Adjust SMOOTHING_TOLERANCE_MM in src/line_smoothing.py.
    project_dir = Path(__file__).resolve().parent
    csv_path = project_dir / 'data' / 'Real skate data 3.csv'
    input_in_inches = True  # False for mm CSVs; True converts both X and Z to mm.

    points = load_probe_csv(csv_path, input_in_inches=input_in_inches)
    result = fit_blade_profile(points)
    # print(f"\nCSV: {csv_path}")
    # print(f"CSV input units: {'inches (converted to mm)' if input_in_inches else 'mm'}")
    # print(f"Smoothing tolerance: +/-{result['smoothing_tolerance_mm']:g} mm in Z")
    # print(f"Overall RMSE: {result['fit_quality']['rmse_mm']:.5f} mm")
    # print(f"Maximum absolute Z residual: {result['fit_quality']['max_absolute_error_mm']:.5f} mm")
    # print(f"Cubic spline sections: {len(result['sections'])}")
    # print('Each section uses Z = a*t^3 + b*t^2 + c*t + d; t = X - section start (mm).')
    # for i, section in enumerate(result['sections'], start=1):
    #     start, end = section['x_bounds_mm']
    #     coefficients = ', '.join(f'{value:.9g}' for value in section['coefficients'])
    #     print(f"Section {i}: X={start:.3f} to {end:.3f} mm; [a, b, c, d]=[{coefficients}]")
    # plot_probe_fit(points, result)
    spline = (result['path_points_mm'])
    generate_gcode(spline, feed_rate=100, filename=project_dir / 'output' / 'blade_profile.gcode')
    send_gcode(project_dir / 'output' / 'blade_profile.gcode', port="COM5", baud=115200)

if __name__ == '__main__':
    main()


