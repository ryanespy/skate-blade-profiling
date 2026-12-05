"""GRBL probing in one connection, retaining the homed work coordinates."""
import csv
import math
import re
import time
from pathlib import Path

import serial


class ProbeController:
    def __init__(self, stream, log_path=None):
        self.stream = stream
        self._incoming = b""
        self.log_path = Path(log_path) if log_path is not None else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(self, direction, value):
        if self.log_path is not None:
            with self.log_path.open('a', encoding='utf-8') as log:
                log.write(f'{time.monotonic():.3f} {direction} {value!r}\n')

    def _read_line(self):
        # Serial readline() can return a fragment when its timeout expires.
        # Keep fragments until the GRBL newline arrives, across calls.
        if b"\n" not in self._incoming:
            chunk = self.stream.readline()
            if chunk:
                self._log('RX', chunk)
            self._incoming += chunk
        if b"\n" not in self._incoming:
            return ""
        raw, self._incoming = self._incoming.split(b"\n", 1)
        return raw.decode(errors="replace").strip()

    def command(self, command, timeout=15):
        print(f"> {command}")
        self._log('TX', command)
        self.stream.write((command + "\n").encode())
        self.stream.flush()
        deadline = time.monotonic() + timeout
        next_query = time.monotonic() + 2
        last_status = 'no status received'
        replies = []
        while time.monotonic() < deadline:
            if time.monotonic() >= next_query:
                # Keep the same reader: status() here could swallow the pending ok.
                # '?' is realtime and does not resend or queue the motion.
                self.stream.write(b'?')
                self.stream.flush()
                next_query = time.monotonic() + 2
            line = self._read_line()
            if not line:
                continue
            replies.append(line)
            if line == "ok":
                return replies
            if line.startswith(("error:", "ALARM:", "Grbl ")):
                raise RuntimeError(f"{command}: {line}")
            if line.startswith('<') and line.endswith('>'):
                last_status = line
                state = line[1:-1].split('|')[0]
                print(f'  Waiting for acknowledgment: {line}')
                if state in {'Alarm', 'Sleep', 'Check'} or state.startswith(('Hold', 'Door')):
                    raise RuntimeError(f'{command}: controller stopped: {line}')
        raise TimeoutError(f"No acknowledgment for {command} after {timeout:g}s; "
                           f"last status: {last_status}; motion may still be active. "
                           "Idle without ok means the acknowledgment is missing, not successful completion. "
                           "Command was not resent.")

    def status(self):
        self.stream.write(b"?")
        self.stream.flush()
        deadline = time.monotonic() + 3
        next_query = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            line = self._read_line()
            if line.startswith(("ALARM:", "Grbl ")):
                raise RuntimeError(line)
            if line.startswith("<") and line.endswith(">"):
                fields = line[1:-1].split("|")
                if re.fullmatch(r"(?:Idle|Run|Jog|Alarm|Check|Home|Sleep|Hold:[01]|Door:[0-3])", fields[0]):
                    return fields[0], dict(f.split(":", 1) for f in fields[1:] if ":" in f)
                print(f"Ignoring malformed GRBL status: {line!r}")
            if time.monotonic() >= next_query:
                self.stream.write(b"?")
                self.stream.flush()
                next_query = time.monotonic() + 0.5
        raise TimeoutError("No GRBL status response")

    def wait_idle(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state, fields = self.status()
            if state == "Idle":
                return fields
            if state != "Run":
                raise RuntimeError(f"Unexpected machine state: {state}")
            time.sleep(0.1)
        raise TimeoutError("Motion timeout; controller may still be moving")

    def move(self, *, feed, timeout, x=None, z=None):
        axes = " ".join(f"{axis}{value:.4f}" for axis, value in (("X", x), ("Z", z))
                        if value is not None)
        self.command(f"G1 {axes} F{feed:g}", timeout=max(15, timeout))
        self.wait_idle(timeout)

    def run_file(self, path, timeout=600, *, setting_overrides=None):
        print(f'Sending {path}')
        for line_number, raw in enumerate(Path(path).read_text().splitlines(), start=1):
            command = raw.split(";", 1)[0].strip()
            if command:
                key = command.split('=', 1)[0]
                if setting_overrides is not None and key in setting_overrides:
                    command = f'{key}={setting_overrides[key]:g}'
                try:
                    self.command(command, timeout=max(120, timeout))
                except (TimeoutError, RuntimeError) as exc:
                    raise type(exc)(f'{path}, line {line_number}: {exc}') from exc
        self.wait_idle(timeout)

    def hold(self):
        # A Python exception or Ctrl+C must not silently leave queued motion running.
        self.stream.write(b"!")
        self.stream.flush()

    def stop_now(self):
        """Feed hold, then soft reset: GRBL drops all queued motion and switches the spindle
        off at once. It forgets its position, so it must be homed again; every run homes first.
        Never raises, so the error that led here is the one reported."""
        try:
            self.stream.write(b"!")
            self.stream.write(b"\x18")
            self.stream.flush()
            self._log('TX', 'feed hold + soft reset')
        except Exception as exc:
            print(f'Could not send the soft reset: {exc}')


def probe_blade(controller, *, x_position, z_start, probe_direction, csv_path,
                x_end=None, x_step=1.0, z_max=4.0,
                probe_feed=145.0, travel_feed=550.0, max_misses=3, retract_mm=2.0,
                x_feed=650.0, z_above_last=None):
    """Call after homing. Return successful absolute work-coordinate X/Z pairs.

    Scan only in negative X, away from the motor. Probe in positive Z toward
    the absolute ceiling set by z_max and the machine limit; after
    contact retract retract_mm before moving X. Misses return to their starting Z.
    With z_above_last set, z_max is the ceiling only until the first contact; after
    that each touch searches at most z_above_last above the last contact (never
    above z_max). z_start is the initial clearance plane. No tool offset is
    applied: measurements describe the electrical probe's contact point.
    """
    values = [x_position, z_start, x_step, z_max, probe_feed, travel_feed, retract_mm, x_feed]
    if x_end is not None:
        values.append(x_end)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Probe settings must be finite")
    if probe_direction != 1 or min(x_step, z_max, probe_feed, travel_feed, retract_mm, x_feed) <= 0:
        raise ValueError("Invalid probe direction, spacing, distance, or feed")
    if not 0 <= z_start < z_max:
        raise ValueError('Require 0 <= Z start < Z ceiling')   # the Z travel limit is checked below
    if not isinstance(max_misses, int) or max_misses < 1:
        raise ValueError("max_misses must be a positive integer")
    if z_above_last is not None and not (math.isfinite(z_above_last) and z_above_last > 0):
        raise ValueError("z_above_last must be a positive distance")

    settings = {}
    for line in controller.command("$$"):
        match = re.match(r"\$(\d+)=([\d.+-]+)", line)
        if match:
            settings[int(match[1])] = float(match[2])
    if settings.get(23) != 5:
        raise ValueError("This workflow requires $23=5 (negative X/Z homing)")
    # Keep both ends at least the homing pull-off distance from the switches.
    margin = settings[27]
    x_limit, z_limit = settings[130] - 2 * margin, settings[132] - 2 * margin
    x_end = 0.0 if x_end is None else x_end
    z_ceiling = min(z_max, z_limit)
    if not 0 <= x_end <= x_position <= x_limit:
        raise ValueError(f"Require 0 <= X end <= X start <= {x_limit:g} mm for negative-X scanning")
    if not 0 <= z_start < z_ceiling:
        raise ValueError(f"Z start must be below the active probe ceiling ({z_ceiling:g} mm)")

    # Make reports unambiguously machine coordinates in mm (persistent settings).
    controller.command("$13=0")
    controller.command("$10=1")
    for command in ("G21", "G94", "G54", "G90", "G49"):
        controller.command(command)
    fields = controller.wait_idle(5)
    if "P" in fields.get("Pn", ""):
        raise RuntimeError("Probe already touching before positioning")
    origin = tuple(map(float, fields["MPos"].split(",")))
    # Caller homes and zeros X/Z immediately before this function.
    controller.move(z=z_start, feed=travel_feed, timeout=60 * abs(z_start) / travel_feed + 30)
    controller.move(x=x_position, feed=x_feed, timeout=60 * abs(x_position) / x_feed + 30)

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    misses_path = csv_path.with_name(csv_path.stem + "_attempts.csv")
    points, misses, index = [], 0, 0
    current_start = z_start
    with csv_path.open("w", newline="") as measurements, misses_path.open("w", newline="") as attempts:
        writer, log = csv.writer(measurements), csv.writer(attempts)
        writer.writerow(["x_mm", "z_mm"])
        log.writerow(["x_mm", "z_mm", "contact"])
        measurements.flush()
        attempts.flush()
        while x_position - index * x_step >= x_end - 1e-8:
            x = x_position - index * x_step
            if index:
                controller.move(x=x, feed=x_feed, timeout=60 * x_step / x_feed + 30)
            fields = controller.wait_idle(5)
            if "P" in fields.get("Pn", ""):
                raise RuntimeError("Probe still touching at clearance height; stopping")
            # This touch's ceiling: z_max until the first contact, then (if set) no more
            # than z_above_last above the last contact.
            touch_ceiling = z_ceiling
            if z_above_last is not None and points:
                touch_ceiling = min(z_ceiling, points[-1][1] + z_above_last)
            if touch_ceiling - current_start < 0.001:
                raise RuntimeError("No Z probing travel remains within configured bounds")
            replies = controller.command(f"G38.3 Z{touch_ceiling:.4f} F{probe_feed:g}",
                                         timeout=60 * (touch_ceiling - current_start) / probe_feed + 30)
            reports = [r for r in replies if r.startswith("[PRB:")]
            if len(reports) != 1:
                raise RuntimeError("Missing or ambiguous GRBL probe result")
            coordinates, success = reports[0][5:-1].rsplit(":", 1)
            machine = tuple(map(float, coordinates.split(",")))
            if len(machine) != 3 or success not in {"0", "1"} or not all(map(math.isfinite, machine)):
                raise RuntimeError("Invalid GRBL probe result")
            measured_x, measured_z = machine[0] - origin[0], machine[2] - origin[2]
            contact = success == "1"
            log.writerow([f"{measured_x:.4f}", f"{measured_z:.4f}", int(contact)])
            attempts.flush()
            if contact:
                points.append((measured_x, measured_z))
                writer.writerow([f"{measured_x:.4f}", f"{measured_z:.4f}"])
                measurements.flush()
                misses = 0
                current_start = measured_z - probe_direction * retract_mm
                current_start = max(0.0, min(z_limit, current_start))
            else:
                misses += 1
            print(f"X={measured_x:.3f}, Z={measured_z:.3f}: {'contact' if contact else 'MISS'} ({misses} consecutive misses)")
            controller.move(z=current_start, feed=travel_feed,
                            timeout=60 * max(z_max, retract_mm) / travel_feed + 30)
            if "P" in controller.wait_idle(5).get("Pn", ""):
                raise RuntimeError("Probe did not release after retracting")
            if misses >= max_misses:
                print("Stopped: three consecutive misses" if max_misses == 3 else "Stopped: miss limit")
                break
            index += 1
        else:
            print("Stopped: configured X travel boundary")
    # Return to the initial clearance plane before any longer traverse/cut.
    controller.move(z=z_start, feed=travel_feed, timeout=60 * z_limit / travel_feed + 30)
    # The fitter/CSV loader requires increasing X; attempts retain scan order.
    points.sort(key=lambda point: point[0])
    with csv_path.open('w', newline='') as measurements:
        writer = csv.writer(measurements)
        writer.writerow(['x_mm', 'z_mm'])
        writer.writerows((f'{x:.4f}', f'{z:.4f}') for x, z in points)
    return points


def connect(port="COM5", baud=115200):
    """Opening this port normally resets the Uno; keep it open through cutting."""
    return serial.Serial(port, baud, timeout=0.5)

