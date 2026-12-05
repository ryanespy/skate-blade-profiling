from pathlib import Path
import csv
import os
import re
import time

# These small fits do not benefit from a BLAS worker pool. Set this before
# NumPy/SciPy load so thread buffers do not exhaust laptop memory.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import matplotlib.pyplot as plt

from src.line_smoothing import fit_blade_profile
from src.spline_to_gcode import generate_gcode
from experiments.blade_probe import ProbeController, connect
from experiments.motor_control import send_gcode
from experiments.probing_workflow import run_probing_workflow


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
    outliers = result['outlier_mask']
    ax.scatter(points[~outliers, 0], points[~outliers, 1], s=10, color="black",
               label="Measured points")
    if np.any(outliers):
        ax.scatter(points[outliers, 0], points[outliers, 1], color="tab:orange",
                   marker="x", label="Excluded outliers")
    path = result['path_points_mm']
    ax.plot(path[:, 0], path[:, 1], linewidth=2, label='Smoothed cubic spline')
    residuals = result['residuals_z_mm']
    error_ax.plot(points[:, 0], np.where(outliers, np.nan, residuals))
    if np.any(outliers):
        error_ax.scatter(points[outliers, 0], residuals[outliers], color="tab:orange", marker="x")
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
    plt.show(block=True)


def run_csv():
    # Adjust SMOOTHING_TOLERANCE_MM in src/line_smoothing.py.
    project_dir = Path(__file__).resolve().parent
    csv_path = project_dir / 'data' / 'Real skate data 3.csv'
    input_in_inches = True  # False for mm CSVs; True converts both X and Z to mm.

    points = load_probe_csv(csv_path, input_in_inches=input_in_inches)
    result = fit_blade_profile(points)
    spline = (result['path_points_mm'])
    generate_gcode(spline, feed_rate=300, filename=project_dir / 'output' / 'blade_profile.gcode')
    send_gcode(project_dir / 'output' / 'blade_profile.gcode',
               port="COM5", baud=115200,
               homing_file=project_dir / 'output' / 'homing.gcode')


def probe_and_cut():
    # Physical wheel contact-point offsets relative to the probe tip, in mm.
    x_offset_mm = 50.0
    z_offset_mm = -2.0

    # Probing. x_step_mm: distance between touches along the blade. Smaller = more points and
    # better ends, but a longer scan and a slower fit (0.5 mm: about twice the scan time of
    # 1 mm). Above 2 mm the fit starts rejecting good points on the curved ends.
    # z_max_mm: ceiling for the first touch, and the highest any touch may search.
    # z_above_last_mm: after the first contact, each touch searches at most this far above
    #   the last contact (None = every touch searches up to z_max_mm).
    # x_start_mm: X of the first touch (the toe end); the scan runs toward X = 0 from here.
    # retract_mm: how far Z drops after each contact before moving to the next X, so the
    # probe is clear of the blade (it cannot go below Z = 0).
    retract_mm = 5.0
    x_step_mm = 1
    z_max_mm = 17.0
    z_above_last_mm = 1.5
    x_start_mm = 320.0

    # Editable feed rates, all in mm/min.
    probe_feed = 100.0    # Z searching up for each touch (G38.3); slow = gentle on the probe.
    travel_feed = 200.0   # Z positioning and the drop after each touch.
    x_feed = 2000.0      # X positioning, scanning, and return paths.
    cut_feed = 500.0
    homing_search_feed = 600.0    # first, fast approach to each switch ($25); Z is capped at 500 by $112
    homing_approach_feed = 60.0   # second, slow approach that sets home ($24); gentle and repeatable

    # Grinding settings. The touchscreen (ui_server.py) replaces cut_feed and these with
    # the values picked on CHECK THE WHEEL.
    depth_per_pass_mm = 0.05  # each pass after the first cuts this much deeper
    spindle_rpm = 3000        # None: the grinder is on its own switch. A number starts it
    #                           with M3 and stops it with M5 (GRBL $30 = rpm at full output).
    # When the scan ends on misses (the end of the blade), carry the cut this far past the
    # last contact, along the slope of a straight line fitted through the valid contacts in
    # the last 3 mm of the scan. The misses are not used.
    end_extension_mm = 3.0
    with run_probing_workflow(
        x_offset_mm=x_offset_mm, z_offset_mm=z_offset_mm,
        probe_feed=probe_feed, travel_feed=travel_feed, x_feed=x_feed,
        cut_feed=cut_feed, homing_search_feed=homing_search_feed,
        homing_approach_feed=homing_approach_feed, end_extension_mm=end_extension_mm,
        x_step_mm=x_step_mm, z_max_mm=z_max_mm, x_start_mm=x_start_mm, retract_mm=retract_mm,
        z_above_last_mm=z_above_last_mm,
    ) as job:
        plot_probe_fit(job.points, job.fit)
        while True:
            answer = input('Execute the generated grinding path? [Y/n]: ').strip().lower()
            if answer in ('', 'y', 'yes'):
                while True:
                    try:
                        pass_count = int(input('How many cutting passes? (1 or more): ').strip())
                        if pass_count > 0:
                            break
                    except ValueError:
                        pass
                    print('Enter a positive whole number of passes.')
                job.send_gcode(pass_count=pass_count, depth_per_pass_mm=depth_per_pass_mm,
                               spindle_rpm=spindle_rpm)
                break
            if answer in ('n', 'no'):
                print('Cut skipped. Measurements and generated G-code are saved.')
                break
            print('Enter Y or n.')

def cut_only():
    """Home, replay a specific grinding pass without probing, and retract to work Z zero."""
    output_dir = Path(__file__).resolve().parent / "output"
    profile = output_dir / "blade_profile_verified.gcode"
    with profile.open() as stream:
        first_move = next((line.strip() for line in stream if line.startswith("G1 ")), "")
    start = re.fullmatch(r"G1 X(-?\d+\.\d+) Z(-?\d+\.\d+)", first_move)
    if start is None:
        raise ValueError(f"{profile.name}: expected a generated G1 X/Z start move")
    start_x, start_z = map(float, start.groups())

    with connect("COM5", 115200) as stream:
        time.sleep(2)
        stream.reset_input_buffer()
        controller = ProbeController(stream)
        try:
            controller.command("$I")
            state, _ = controller.status()
            if state not in {"Idle", "Alarm"}:
                raise RuntimeError(f"Cannot home from {state}")
            controller.run_file(output_dir / "homing.gcode",
                                setting_overrides={"$24": 60, "$25": 600})
            controller.move(x=start_x, feed=1000, timeout=60)
            controller.move(z=start_z, feed=145, timeout=60)
            controller.run_file(profile)
            controller.move(z=0.0, feed=800, timeout=60)
        except BaseException:
            controller.hold()
            raise

if __name__ == '__main__':
    # cut_only()
    probe_and_cut()
