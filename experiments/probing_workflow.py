"""Home, measure the blade, fit a curve, and optionally execute its path."""
import argparse
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from experiments.blade_probe import ProbeController, connect, probe_blade
from src.line_smoothing import fit_blade_profile
from src.spline_to_gcode import generate_gcode

def scan_ended_on_misses(attempts_path):
    """True when the scan stopped on consecutive misses (it ran off the end of the blade),
    not at its X boundary. Read from the attempts log, whose rows are in scan order."""
    attempts_path = Path(attempts_path)
    if not attempts_path.exists():
        return False
    rows = attempts_path.read_text().strip().splitlines()[1:]
    return bool(rows) and rows[-1].rsplit(',', 1)[-1].strip() == '0'


def extend_past_last_contact(path_points, points, fit, extend_mm, slope_window_mm=3.0):
    """Add one point extend_mm beyond the low-X end of the fitted path (where scanning ends).
    Its slope is a least-squares line through the contacts the fit kept within the last
    slope_window_mm of the scan (at least the last two), so probe noise on any single touch
    barely moves it at any X step. path_points and points are in probe coordinates with X
    increasing. Misses are never part of points."""
    if extend_mm <= 0:
        return path_points
    valid = np.asarray(points)[~np.asarray(fit['outlier_mask'], dtype=bool)]
    if len(valid) < 2:
        return path_points
    end = valid[valid[:, 0] <= valid[0, 0] + slope_window_mm + 1e-9]
    if len(end) < 2:
        end = valid[:2]
    slope = np.polyfit(end[:, 0], end[:, 1], 1)[0]
    x_end, z_end = path_points[0]
    return np.vstack([[x_end - extend_mm, z_end - slope * extend_mm], path_points])


@dataclass
class ProbedBlade:
    controller: ProbeController
    points: np.ndarray
    fit: dict
    path: np.ndarray
    gcode_path: Path
    csv_path: Path
    args: argparse.Namespace

    def send_gcode(self, *, pass_count, cut_feed=None, depth_per_pass_mm=0.05,
                   spindle_rpm=None, spinup_s=3.0):
        """Execute on the original connection, retaining the homed origin.

        cut_feed: cutting speed in mm/min (default: --cut-feed).
        depth_per_pass_mm: each pass after the first cuts this much deeper in Z.
        spindle_rpm: None leaves the grinder on its own switch. A number starts it with
            M3 before the first pass, waits spinup_s, and stops it with M5 after the retract.
            GRBL scales it against $30, so $30 must be the grinder's rpm at full output.
        """
        if isinstance(pass_count, bool) or not isinstance(pass_count, int) or pass_count < 1:
            raise ValueError('Pass count must be a positive integer')
        controller, args, path = self.controller, self.args, self.path
        cut_feed = float(args.cut_feed if cut_feed is None else cut_feed)
        if not (np.isfinite(cut_feed) and cut_feed > 0):
            raise ValueError('Cut feed must be a positive number of mm/min')
        depth_per_pass_mm = float(depth_per_pass_mm)
        if not (np.isfinite(depth_per_pass_mm) and 0 <= depth_per_pass_mm <= 0.5):
            raise ValueError('Depth per pass must be from 0 to 0.5 mm')
        if spindle_rpm is not None:
            spindle_rpm = float(spindle_rpm)
            if not (np.isfinite(spindle_rpm) and spindle_rpm > 0):
                raise ValueError('Spindle speed must be a positive number of rpm')
        state, _ = controller.status()
        if state != 'Idle':
            raise RuntimeError(f'Cannot start cut from {state}')
        settings = {}
        for line in controller.command('$$'):
            if line.startswith(('$130=', '$132=', '$27=', '$30=')):
                key, value = line[1:].split('=', 1)
                settings[int(key)] = float(value)
        if spindle_rpm is not None and spindle_rpm > settings[30]:
            raise ValueError(f'Spindle speed {spindle_rpm:g} rpm is above GRBL $30={settings[30]:g}, '
                             'the speed at full output; no cut sent')
        limits = np.array([settings[130], settings[132]]) - 2 * settings[27]
        # The base path runs in negative X. Multi-pass cuts start in positive X.
        first_path = path[::-1] if pass_count > 1 else path
        passes = []
        for index in range(pass_count):
            direction = first_path if index % 2 == 0 else first_path[::-1]
            passes.append(direction + np.array([0.0, index * depth_per_pass_mm]))
        for pass_path in passes:
            if not np.isfinite(pass_path).all() or np.any(pass_path < 0) or np.any(pass_path > limits):
                raise ValueError('A cutting pass exceeds configured X/Z travel; no cut sent')
        files = []
        for index, pass_path in enumerate(passes, start=1):
            filename = self.gcode_path.with_name(f'{self.gcode_path.stem}_pass_{index}.gcode')
            # M2 also switches the spindle off, so with the grinder under control the program
            # ends with M5 after the retract instead of at the end of the last pass.
            generate_gcode(pass_path, feed_rate=cut_feed, filename=filename,
                           end_program=index == pass_count and spindle_rpm is None)
            files.append(filename)
        start_x = float(first_path[0, 0])
        distance = args.x_position + abs(start_x)
        controller.move(x=start_x, feed=args.x_feed,
                        timeout=60 * (distance + 5) / args.x_feed + 30)
        spindle_on = False
        try:
            if spindle_rpm is not None:
                print(f'Starting grinder at {spindle_rpm:g} rpm')
                spindle_on = True   # set first: a failure while M3 is in flight must still stop it
                controller.command(f'M3 S{spindle_rpm:g}')
                controller.command(f'G4 P{spinup_s:g}', timeout=spinup_s + 15)  # reach speed before contact
            current_z = args.z_start
            for index, (pass_path, filename) in enumerate(zip(passes, files), start=1):
                print(f'Cutting pass {index}/{pass_count}: Z shift +{(index - 1) * depth_per_pass_mm:.2f} mm')
                # Consecutive passes share an X endpoint. Set the next Z before reversing.
                start_z = float(pass_path[0, 1])
                controller.move(z=start_z, feed=args.probe_feed,
                                timeout=60 * abs(start_z - current_z) / args.probe_feed + 30)
                duration = float(np.linalg.norm(np.diff(pass_path, axis=0), axis=1).sum()) * 60 / cut_feed
                controller.run_file(filename, timeout=duration + 60)
                current_z = float(pass_path[-1, 1])
            controller.move(z=args.z_start, feed=args.travel_feed,
                            timeout=60 * abs(current_z - args.z_start) / args.travel_feed + 30)
            if spindle_on:
                controller.command('M5')
                spindle_on = False
                print('Grinder stopped')
        except BaseException:
            if spindle_on:
                controller.stop_now()   # a feed hold alone would leave the wheel spinning
            raise
        print(f'All {pass_count} cut passes complete; Z retracted.')


@contextmanager
def run_probing_workflow(*, x_offset_mm=37.0, z_offset_mm=-2.0,
                         probe_feed=145.0, travel_feed=550.0, x_feed=650.0,
                         cut_feed=300.0, homing_search_feed=600.0,
                         homing_approach_feed=530.0, end_extension_mm=0.0,
                         x_step_mm=1.0, z_max_mm=4.0, x_start_mm=None, retract_mm=None,
                         z_above_last_mm=None):
    """Offsets describe the wheel contact point relative to the probe tip. If the scan ends
    on misses, the cut continues end_extension_mm past the last contact (0 = off).
    x_step_mm is the spacing between touches; z_max_mm the highest Z a touch searches to;
    x_start_mm the first touch's X (None: --x-position, default 320)."""
    if not all(np.isfinite(value) for value in (x_offset_mm, z_offset_mm)):
        raise ValueError('Wheel offsets must be finite millimeter values')
    parser = argparse.ArgumentParser(description="Home, probe, preview the fit, then ask whether to cut.")
    parser.add_argument('--x-position', type=float, default=320.0, help='First X in mm from home; scan proceeds in negative X')
    parser.add_argument('--x-end', type=float, help='Lowest allowed X; defaults to 0 mm, must not exceed starting X')
    parser.add_argument('--z-start', type=float, default=0.0, help='Initial clearance Z in mm from home (default 0)')
    parser.add_argument('--probe-direction', type=int, choices=(1,), default=1, help='Probe positive Z toward motor, up to the z_max_mm ceiling')
    parser.add_argument('--retract-mm', type=float, default=2.0, help='Back off this far after contact before advancing X')
    parser.add_argument('--probe-feed', type=float, default=probe_feed, help='Probe speed in mm/min')
    parser.add_argument('--travel-feed', type=float, default=travel_feed, help='Z position/retract speed in mm/min')
    parser.add_argument('--x-feed', type=float, default=x_feed, help='X positioning and scan speed in mm/min')
    parser.add_argument('--cut-feed', type=float, default=cut_feed, help='Generated cutting speed in mm/min')
    parser.add_argument('--port', default='COM5')
    args = parser.parse_args()
    if x_start_mm is not None:
        args.x_position = float(x_start_mm)   # also used later for the cut's travel timeout
    if retract_mm is not None:
        args.retract_mm = float(retract_mm)   # Z drop after each contact (--retract-mm, default 2)
    feeds =(args.probe_feed, args.travel_feed, args.x_feed, args.cut_feed,
             homing_search_feed, homing_approach_feed)
    if not all(np.isfinite(feed) and feed > 0 for feed in feeds):
        parser.error('All feed rates must be finite and positive (mm/min)')
    project_dir = Path(__file__).resolve().parents[1]
    stamp = time.strftime('%Y%m%d_%H%M%S')
    csv_path = project_dir / 'data' / f'probe_{stamp}.csv'
    gcode_path = project_dir / 'output' / 'blade_profile.gcode'
    with connect(args.port) as stream:
        log_path = project_dir / 'output' / f'serial_{stamp}.log'
        controller = ProbeController(stream, log_path=log_path)
        print(f'Serial diagnostic log: {log_path}')
        try:
            time.sleep(2)
            stream.reset_input_buffer()
            controller.command('$I')
            state, _ = controller.status()
            if state not in {'Idle', 'Alarm'}:
                raise RuntimeError(f'Cannot home from {state}')
            controller.run_file(project_dir / 'output' / 'homing.gcode', timeout=600,
                                setting_overrides={'$24': homing_approach_feed,
                                                   '$25': homing_search_feed})
            points = probe_blade(controller, x_position=args.x_position,
                                 z_start=args.z_start, probe_direction=args.probe_direction,
                                 x_end=args.x_end, csv_path=csv_path,
                                 probe_feed=args.probe_feed, travel_feed=args.travel_feed,
                                 retract_mm=args.retract_mm, x_feed=args.x_feed,
                                 x_step=x_step_mm, z_max=z_max_mm, z_above_last=z_above_last_mm)
            print(f'Measurements saved to {csv_path}')
            if len(points) < 3:
                raise RuntimeError('Need at least three contacts to fit; measurements were saved, no cut sent')
            result = fit_blade_profile(np.asarray(points))
            path = result['path_points_mm']
            if scan_ended_on_misses(csv_path.with_name(csv_path.stem + '_attempts.csv')):
                path = extend_past_last_contact(path, points, result, end_extension_mm)
                if end_extension_mm > 0:
                    print(f'Scan ended on misses: cut continues {end_extension_mm:g} mm past the last contact')
            path = path[::-1].copy()  # Cut in negative X.
            # Offsets describe the wheel contact point relative to the probe.
            # Move the carriage oppositely to place the wheel on the measured surface.
            path[:, 0] -= x_offset_mm
            path[:, 1] -= z_offset_mm
            gcode_path.parent.mkdir(parents=True, exist_ok=True)
            generate_gcode(path, feed_rate=args.cut_feed, filename=gcode_path)
            print(f'Generated {gcode_path}; RMSE={result["fit_quality"]["rmse_mm"]:.5f} mm')
            print('Probe complete and retracted. Close the preview to answer the cut prompt.')
            yield ProbedBlade(controller, np.asarray(points), result, path, gcode_path, csv_path, args)
        except BaseException:
            controller.hold()
            raise




