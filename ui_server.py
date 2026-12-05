#!/usr/bin/env python3
"""Touchscreen bridge for the skate sharpener. Put this file, ui_machine.py, ui_sim_grbl.py
and the skate-sharpener HTML page in the repo root, next to main_vFinal.py.

To run the sharpener, with the Arduino (GRBL) plugged in by USB:

    python3 ui_server.py --serial /dev/ttyACM0     Raspberry Pi (a clone Uno may be /dev/ttyUSB0)
    python ui_server.py --serial COM5              Windows (the Arduino's COM port in Device Manager)

then open http://localhost:8000 in the Pi's browser. The first line printed should end with
"(GRBL on <port>)". Never add --simulate to run the machine: it replaces the Arduino with a
pretend controller and never opens the serial port; it exists only to test this software
with nothing plugged in. Standard library only; the machine code
it calls needs what main_vFinal.py already needs (numpy, scipy, pyserial, matplotlib).

The page never talks to GRBL. It sends five commands and reads one status:

    POST /api/probe/start     home, probe, fit           (START PROBING on ATTACH THE PROBE;
                              {"quick": true} = QUICK PROBE, see ui_machine.QUICK_PROBE_*)
    POST /api/probe/cancel    feed hold, end the run     (CANCEL while probing)
    POST /api/grind/start     {"passes": N, "rpm": R,    (START GRINDING on SELECT CYCLES;
                               "feed": F, "depth": D}     rpm/feed/depth from CHECK THE WHEEL)
    POST /api/grind/stop      feed hold, end the run     (STOP while grinding)
    POST /api/reset           end whatever is running    (returning home)
    POST /api/estop           halt GRBL now, cut relay   (red STOP, top left of every screen)
    POST /api/estop/reset     release the latched STOP   (RESET on the STOP screen)
    GET  /api/state           everything the screen draws

Try one by hand:  curl -s localhost:8000/api/state | python3 -m json.tool

STOP and CANCEL send GRBL's feed hold, which is what the repo does on Ctrl+C. That halts the
carriage. It does not retract Z. While the grinder is running, the cutting code follows the
hold with a soft reset, which switches the spindle output off; a grinder on its own switch
keeps running.
"""
import argparse
import json
import queue
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import ui_machine

HERE = Path(__file__).resolve().parent
STOP_WAIT_S = 10       # how long a stop may take before the screen is told it failed


class Stopped(Exception):
    """Raised inside the machine code once the operator has asked it to stop."""


class Refused(Exception):
    """A command that makes no sense right now. Nothing was sent to the machine."""


class Session:
    """One sharpening on its own thread: home, probe, wait at review, grind."""

    def __init__(self, simulate, quick=False):
        self.simulate = simulate
        self.quick = quick     # QUICK PROBE: 8 mm touches checked against a saved full scan
        self.lock = threading.Lock()
        self.phase = 'probing'
        self.error = None
        self.stop_requested = threading.Event()
        self.decision = queue.Queue()
        self.controller = None
        self.expected_mm = 1.0
        self.started = time.monotonic()
        self.probe_ended = None
        self.first_x = None
        self.scanned_mm = 0.0
        self.attempts = self.contacts = self.misses = 0
        self.profile = None
        self.passes_total = self.passes_done = 0
        self.cut = None        # {'rpm', 'feed', 'depth'} sent with START GRINDING
        self.pass_questions = 0
        self.pass_fraction = 0.0
        self.position = None
        self.grind_started = self.grind_ended = None
        self.thread = threading.Thread(target=self._run, name='sharpening', daemon=True)

    # -- called by ui_machine, on this session's thread ---------------------------------------
    def check(self):
        if self.stop_requested.is_set():
            raise Stopped()

    def bind(self, controller):
        self.controller = controller

    def touch(self, x_mm, contact):
        with self.lock:
            if self.first_x is None:
                self.first_x = x_mm
            self.scanned_mm = abs(x_mm - self.first_x)
            self.attempts += 1
            self.contacts += contact
            self.misses += not contact

    @property
    def has_profile(self):
        return self.profile is not None

    def profile_ready(self, **profile):
        with self.lock:
            self.profile = profile
            self.probe_ended = time.monotonic()
            self.phase = 'probed'
        print(f'[ui] profile ready: {len(profile["points"])} points over {profile["length_mm"]:.0f} mm')

    def wait_for_operator(self):
        """Blocks while the operator reviews the profile, removes the probe, closes the
        housing and picks a cycle count. Returns that count, or None if they walked away."""
        passes = self.decision.get()
        with self.lock:
            if passes is None or self.stop_requested.is_set():
                return None
            self.passes_total = passes
            self.grind_started = time.monotonic()
            self.phase = 'grinding'
        return passes

    def take_pass_question(self):
        self.pass_questions += 1
        return self.pass_questions <= 2 and self.passes_total > 0

    def pass_started(self, number):
        with self.lock:
            self.pass_fraction = 0.0
        print(f'[ui] pass {number}/{self.passes_total} started')

    def pass_progress(self, fraction, position):
        with self.lock:
            self.pass_fraction, self.position = min(1.0, fraction), min(1.0, max(0.0, position))

    def pass_done(self, number):
        with self.lock:
            self.passes_done, self.pass_fraction = number, 0.0

    # -- called by the bridge, on a web request's thread -----------------------------------------
    def approve(self, passes, cut):
        self.cut = cut
        self.decision.put(passes)
        deadline = time.monotonic() + 2
        while self.phase == 'probed' and time.monotonic() < deadline:
            time.sleep(0.005)   # so the reply to the screen already says "grinding"

    def emergency_stop(self):
        """The red STOP: tell the run to end, and halt GRBL at once without waiting for it."""
        self.stop_requested.set()
        self.decision.put(None)
        if self.controller is not None:
            self.controller.stop_now()   # feed hold + soft reset; never raises

    def leave(self):
        moving = self.phase in ('probing', 'grinding')
        self.stop_requested.set()
        self.decision.put(None)
        if moving and self.controller is not None:
            try:
                self.controller.hold()
            except Exception:
                traceback.print_exc()

    def _run(self):
        outcome, error = 'error', None
        try:
            ui_machine.run(self, simulate=self.simulate)
        except BaseException as exc:   # includes argparse's SystemExit
            if isinstance(exc, Stopped) or self.stop_requested.is_set():
                outcome = 'stopped' if self.grind_started else 'idle'
            else:
                traceback.print_exc()
                error = str(exc).strip() or type(exc).__name__
                if isinstance(exc, SystemExit):
                    error = 'The machine code rejected its options; check WORKFLOW_ARGS in ui_machine.py.'
        else:
            if self.grind_started is None:
                outcome = 'idle'
                if not self.stop_requested.is_set():
                    outcome, error = 'error', 'The machine code finished without grinding.'
            elif self.stop_requested.is_set() and self.passes_done < self.passes_total:
                outcome = 'stopped'
            else:
                outcome = 'done'
        now = time.monotonic()
        with self.lock:
            if self.probe_ended is None:
                self.probe_ended = now
            if self.grind_started is not None:
                self.grind_ended = now
            self.phase, self.error = outcome, error
        print(f'[ui] sharpening ended: {outcome}' + (f' ({error})' if error else ''))

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            probe = {
                'progress': 1.0 if self.profile else min(1.0, self.scanned_mm / max(self.expected_mm, 1.0)),
                'elapsed_s': (self.probe_ended or now) - self.started,
                'attempts': self.attempts, 'contacts': self.contacts, 'misses': self.misses,
            }
            if self.phase == 'probed':
                probe.update(self.profile)
            grind = {'passes_total': self.passes_total, 'passes_done': self.passes_done,
                     'progress': 0.0, 'position': None, 'elapsed_s': 0.0}
            if self.grind_started is not None:
                grind['elapsed_s'] = (self.grind_ended or now) - self.grind_started
                grind['progress'] = min(1.0, (self.passes_done + self.pass_fraction) / self.passes_total)
                grind['position'] = self.position
            return {'phase': self.phase, 'error': self.error, 'probe': probe, 'grind': grind}


class Bridge:
    def __init__(self, simulate=None):
        self.simulate = simulate
        self.gate = threading.Lock()   # one command at a time (STOP does not wait for it)
        self.session = None
        self.estopped = False          # latched by STOP until reset from the screen

    def status(self):
        status = {'phase': 'idle', 'error': None,
                  'probe': {'progress': 0.0, 'elapsed_s': 0.0, 'attempts': 0, 'contacts': 0, 'misses': 0},
                  'grind': {'passes_total': 0, 'passes_done': 0, 'progress': 0.0, 'position': None,
                            'elapsed_s': 0.0}}
        session = self.session
        if session is not None:
            status.update(session.snapshot())
        status['probe']['reversed'] = not ui_machine.TOE_AT_HIGH_X   # scanning starts at high X
        status['simulated'] = self.simulate is not None
        status['passes'] = dict(ui_machine.PASSES)
        status['cut'] = {name: dict(limits) for name, limits in ui_machine.CUT_SETTINGS.items()}
        status['estop'] = self.estopped
        status['power_relay'] = ui_machine.POWER_RELAY_PIN is not None
        return status

    def estop(self, body):
        """Runs without the gate, so a command that is still being answered cannot delay it."""
        self.estopped = True
        session = self.session
        if session is not None:
            session.emergency_stop()
        ui_machine.cut_power()

    def reset_estop(self, body):
        session = self.session
        if session is not None and session.thread.is_alive():
            session.thread.join(STOP_WAIT_S)
            if session.thread.is_alive():
                raise RuntimeError(f'The machine code did not stop within {STOP_WAIT_S} s.')
        self.session = None
        self.estopped = False
        ui_machine.restore_power()

    def _end(self, session):
        if session is None or not session.thread.is_alive():
            return
        session.leave()
        session.thread.join(STOP_WAIT_S)
        if session.thread.is_alive():
            raise RuntimeError(f'The machine code did not stop within {STOP_WAIT_S} s.')

    def start_probe(self, body):
        if self.estopped:
            raise Refused('STOP is active. Reset it on the screen first.')
        session = self.session
        if session is not None and session.phase in ('probing', 'grinding'):
            raise Refused('The machine is already running.')
        self._end(session)   # a run waiting at review is told the cut is declined
        self.session = Session(self.simulate, quick=body.get('quick') is True)
        self.session.thread.start()

    def cancel_probe(self, body):
        session = self.session
        if session is not None and session.phase in ('probing', 'probed'):
            self._end(session)
            self.session = None

    def start_grind(self, body):
        if self.estopped:
            raise Refused('STOP is active. Reset it on the screen first.')
        limits = ui_machine.PASSES
        passes = body.get('passes')
        if isinstance(passes, bool) or not isinstance(passes, int) or not limits['min'] <= passes <= limits['max']:
            raise Refused(f'Cycles must be a whole number from {limits["min"]} to {limits["max"]}.')
        cut = {}
        for name, label in (('rpm', 'Wheel speed'), ('feed', 'Feed rate'), ('depth', 'Depth per cycle')):
            value, low, high = body.get(name), ui_machine.CUT_SETTINGS[name]['min'], ui_machine.CUT_SETTINGS[name]['max']
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                raise Refused(f'{label} must be from {low:g} to {high:g}.')
            cut[name] = float(value)
        session = self.session
        if session is None or session.phase != 'probed' or not session.thread.is_alive():
            raise Refused('Probe the blade before grinding.')
        session.approve(passes, cut)

    def stop_grind(self, body):
        self._end(self.session)

    def reset(self, body):
        self._end(self.session)
        self.session = None


ROUTES = {'/api/probe/start': Bridge.start_probe, '/api/probe/cancel': Bridge.cancel_probe,
          '/api/grind/start': Bridge.start_grind, '/api/grind/stop': Bridge.stop_grind,
          '/api/reset': Bridge.reset, '/api/estop': Bridge.estop, '/api/estop/reset': Bridge.reset_estop}
UNGATED = {'/api/estop'}   # never queued behind another command


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    bridge = None
    page = None

    def _send(self, code, body, kind='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def _reply(self, code=200, error=None):
        self._send(code, {'ok': error is None, 'error': error, 'status': self.bridge.status()})

    def do_GET(self):
        path = self.path.split('?', 1)[0]
        if path == '/api/state':
            self._reply()
        elif path in ('/', '/index.html'):
            self._send(200, self.page.read_bytes(), 'text/html; charset=utf-8')
        elif path == '/favicon.ico':
            self._send(204, b'', 'image/x-icon')
        else:
            self._send(404, {'ok': False, 'error': 'Not found.'})

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        raw = self.rfile.read(length) if 0 < length <= 4096 else b''
        self.close_connection = self.close_connection or length > 4096
        action = ROUTES.get(self.path.split('?', 1)[0])
        if action is None:
            return self._send(404, {'ok': False, 'error': 'Not found.'})
        # Other web pages cannot send JSON here without asking first, and they are not answered.
        if (self.headers.get('Content-Type') or '').split(';')[0].strip() != 'application/json':
            return self._reply(415, 'Send application/json.')
        try:
            body = json.loads(raw or b'{}')
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._reply(400, 'The request was not a JSON object.')
        print(f'[ui] {self.path} {body or ""}')
        try:
            if self.path.split('?', 1)[0] in UNGATED:
                action(self.bridge, body)
            else:
                with self.bridge.gate:
                    action(self.bridge, body)
        except Refused as exc:
            return self._reply(409, str(exc))
        except Exception as exc:
            traceback.print_exc()
            return self._reply(500, str(exc))
        self._reply()

    def log_message(self, format, *args):
        pass   # the screen asks for status several times a second


def main(argv=None):
    parser = argparse.ArgumentParser(description='Touchscreen bridge for the skate sharpener.')
    parser.add_argument('--simulate', action='store_true', help='SOFTWARE TESTING ONLY: use a pretend controller instead of the Arduino; nothing moves. '
                             'Leave this off to run the machine.')
    parser.add_argument('--sim-speed', type=float, default=5.0, help='how much faster than life the pretend machine moves')
    parser.add_argument('--sim-blade-mm', type=float, help='pretend blade length (default: EXPECTED_SCAN_MM)')
    parser.add_argument('--serial', help=f'GRBL serial port (default: {ui_machine.SERIAL_PORT}, set in ui_machine.py)')
    parser.add_argument('--host', default='127.0.0.1',
                        help='address to listen on; 0.0.0.0 lets other computers command the machine')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--page', type=Path, help='HTML page to serve (default: newest skate-sharpener*.html here)')
    args = parser.parse_args(argv)

    pages = sorted(HERE.glob('skate-sharpener*.html'), key=lambda path: path.stat().st_mtime)
    Handler.page = args.page or (pages[-1] if pages else None)
    if Handler.page is None or not Handler.page.is_file():
        parser.error('no skate-sharpener*.html next to ui_server.py; pass --page')
    if args.serial:
        ui_machine.SERIAL_PORT = args.serial
    simulate = {'speed': args.sim_speed, 'blade_mm': args.sim_blade_mm} if args.simulate else None
    Handler.bridge = Bridge(simulate)
    ui_machine.setup_power(args.simulate)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    mode = 'SIMULATED controller, nothing will move' if args.simulate else f'GRBL on {ui_machine.SERIAL_PORT}'
    print(f'[ui] {Handler.page.name} at http://{args.host}:{args.port}  ({mode})')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n[ui] stopping')
    finally:
        try:
            Handler.bridge.reset({})   # feed hold if anything is still moving
        except Exception:
            traceback.print_exc()
        server.server_close()


if __name__ == '__main__':
    main()
