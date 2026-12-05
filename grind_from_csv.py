"""Grind again from a saved probe CSV, without probing first.

    python grind_from_csv.py data/probe_20261202_185204.csv --passes 1 --serial COM6

Only valid while the skate is still clamped exactly as it was when that CSV was probed: the
points are positions relative to the homed machine, so the machine homes again first and
then cuts the same path the touchscreen would have cut. If the skate was moved or
re-clamped, probe again instead.

Offsets, feeds, depth per pass and wheel speed are read from probe_and_cut() in
main_vFinal.py, so they always match a normal probe-and-cut run. --depth and --rpm override
those two for this run only. The pass files are written as output/regrind_pass_N.gcode so
the normal blade_profile_pass_N.gcode files are left alone.
"""
import argparse
import ast
import time
from pathlib import Path

import numpy as np

import main_vFinal
from experiments.blade_probe import ProbeController, connect
from experiments.probing_workflow import ProbedBlade, extend_past_last_contact, scan_ended_on_misses
from src import line_smoothing
from src.line_smoothing import fit_blade_profile

PROJECT = Path(__file__).resolve().parent
SETTINGS = ('x_offset_mm', 'z_offset_mm', 'probe_feed', 'travel_feed', 'x_feed', 'cut_feed',
            'homing_search_feed', 'homing_approach_feed', 'depth_per_pass_mm', 'spindle_rpm',
            'end_extension_mm', 'x_step_mm', 'z_max_mm', 'x_start_mm', 'retract_mm',
            'z_above_last_mm')


def probe_and_cut_settings():
    """The literal values assigned at the top of main_vFinal.probe_and_cut()."""
    tree = ast.parse(Path(main_vFinal.__file__).read_text(encoding='utf-8-sig'))  # file starts with a BOM
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'probe_and_cut')
    found = {}
    for node in function.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in SETTINGS:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(SETTINGS) - found.keys()
    if missing:
        raise RuntimeError(f'main_vFinal.probe_and_cut() no longer sets {", ".join(sorted(missing))}')
    return found


def cutting_path(csv_path, settings):
    """Same steps as run_probing_workflow() after probing: fit, reverse, apply wheel offsets."""
    points = main_vFinal.load_probe_csv(csv_path)
    fit = fit_blade_profile(points)
    path = fit['path_points_mm']
    attempts = Path(csv_path).with_name(Path(csv_path).stem + '_attempts.csv')
    if scan_ended_on_misses(attempts):       # same rule as a live probe-and-cut
        path = extend_past_last_contact(path, points, fit, settings['end_extension_mm'])
    path = path[::-1].copy()                  # cut in negative X
    path[:, 0] -= settings['x_offset_mm']
    path[:, 1] -= settings['z_offset_mm']
    return points, fit, path


def main(argv=None):
    parser = argparse.ArgumentParser(description='Home, then grind from a saved probe CSV.')
    parser.add_argument('csv', type=Path, help='probe file, e.g. data/probe_20261202_185204.csv')
    parser.add_argument('--passes', type=int, required=True, help='number of cutting passes')
    parser.add_argument('--serial', required=True, help='GRBL port, e.g. COM6 or /dev/ttyACM0')
    parser.add_argument('--depth', type=float, help='extra depth per pass in mm (default: main_vFinal)')
    parser.add_argument('--rpm', type=float, help='wheel speed (default: main_vFinal)')
    parser.add_argument('--neighbor-tol', type=float,
                        help='this run only: the fit\'s neighbour tolerance in mm (default 0.05, set for '
                             '1 mm spacing; scale it with the X step, e.g. 0.4 for an 8 mm scan)')
    args = parser.parse_args(argv)
    if args.passes < 1:
        parser.error('--passes must be at least 1')
    if args.neighbor_tol is not None:
        if not args.neighbor_tol > 0:
            parser.error('--neighbor-tol must be positive')
        line_smoothing.NEIGHBOR_TOLERANCE_MM = args.neighbor_tol   # read by fit_blade_profile() at call time
        print(f'Fit neighbour tolerance for this run: {args.neighbor_tol:g} mm (file default 0.05)')

    settings = probe_and_cut_settings()
    depth = settings['depth_per_pass_mm'] if args.depth is None else args.depth
    rpm = settings['spindle_rpm'] if args.rpm is None else args.rpm
    points, fit, path = cutting_path(args.csv, settings)
    kept = points[~fit['outlier_mask']]
    print(f'Profile: {args.csv} - {len(points)} points, X {points[0, 0]:g} to {points[-1, 0]:g} mm, '
          f'RMSE {fit["fit_quality"]["rmse_mm"]:.5f} mm')
    print(f'Fit kept {len(kept)} of {len(points)} points (X {kept[0, 0]:g} to {kept[-1, 0]:g}); '
          f'rejected X {[round(float(x)) for x in points[fit["outlier_mask"], 0]] or "none"}')
    print(f'Offsets X {settings["x_offset_mm"]:g} mm, Z {settings["z_offset_mm"]:g} mm | '
          f'{args.passes} pass(es), {depth:g} mm deeper each, feed {settings["cut_feed"]:g} mm/min, '
          f'wheel {"own switch" if rpm is None else f"{rpm:g} rpm"}')
    print(f'Wheel path: X {path[0, 0]:.3f} -> {path[-1, 0]:.3f} mm, Z {path[:, 1].min():.3f} to '
          f'{path[:, 1].max():.3f} mm')
    if input('The machine will home, then grind. Type GRIND to start: ').strip() != 'GRIND':
        print('Nothing sent.')
        return

    run = argparse.Namespace(x_position=settings['x_start_mm'], z_start=0.0, cut_feed=settings['cut_feed'],
                             x_feed=settings['x_feed'], probe_feed=settings['probe_feed'],
                             travel_feed=settings['travel_feed'])
    stamp = time.strftime('%Y%m%d_%H%M%S')
    with connect(args.serial) as stream:
        controller = ProbeController(stream, log_path=PROJECT / 'output' / f'serial_{stamp}.log')
        try:
            time.sleep(2)                    # opening the port resets the Uno
            stream.reset_input_buffer()
            controller.command('$I')
            state, _ = controller.status()
            if state not in {'Idle', 'Alarm'}:
                raise RuntimeError(f'Cannot home from {state}')
            controller.run_file(PROJECT / 'output' / 'homing.gcode', timeout=600,
                                setting_overrides={'$24': settings['homing_approach_feed'],
                                                   '$25': settings['homing_search_feed']})
            job = ProbedBlade(controller, points, fit, path, PROJECT / 'output' / 'regrind.gcode',
                              args.csv, run)
            job.send_gcode(pass_count=args.passes, depth_per_pass_mm=depth, spindle_rpm=rpm)
        except BaseException:
            controller.hold()                # Ctrl+C or any error: stop queued motion
            raise


if __name__ == '__main__':
    main()
