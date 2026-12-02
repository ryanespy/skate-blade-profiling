"""A pretend Uno + GRBL 1.1h, so the whole sharpening can be rehearsed without the machine.

Software testing only: never used to run the machine (see README.md for the real command).
In test mode, ui_server.py hands this to the repo's ProbeController in place of the serial
port. Everything above it is the real code: homing.gcode is sent, probe_blade() probes,
the spline is fitted, the pass files are generated and streamed. Only the metal is imaginary.

It speaks the part of the GRBL protocol the repo uses: `$I`, `$$`, `$n=v`, `$HX`/`$HZ`,
G1, G4, G38.3, G92, M2, M3/M5 with S, and the realtime characters `?`, `!`, `~` and Ctrl-X. Settings are the
ones the real controller reported on 2026-11-19 (output/serial_20261119_212257.log).
"""
import collections
import math
import random
import re
import threading
import time

SETTINGS = {
    0: 10, 1: 25, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 10: 1, 11: 0.010, 12: 0.002, 13: 0,
    20: 0, 21: 0, 22: 1, 23: 5, 24: 530, 25: 1500, 26: 250, 27: 1, 30: 1000, 31: 0, 32: 0,
    100: 400, 101: 250, 102: 800, 110: 500, 111: 500, 112: 500,
    120: 10, 121: 10, 122: 10, 130: 450, 131: 200, 132: 200,
}
PLANNER_BLOCKS = 15  # GRBL withholds `ok` once this many moves are queued


class FakeGrbl:
    """Looks like serial.Serial to the caller. Motion takes real time, divided by `speed`."""

    def __init__(self, *, blade_mm=(120.0, 330.0), speed=1.0, late_rate=0.03, miss_rate=0.01,
                 noise_mm=0.006, seed=7):
        self.timeout = 0.5
        self.speed = max(float(speed), 0.01)
        self.blade_mm = blade_mm
        # A real probe sometimes triggers late or not at all; so does this one.
        self.late_rate, self.miss_rate, self.noise_mm = late_rate, miss_rate, noise_mm
        self._random = random.Random(seed)
        self._lock = threading.RLock()
        self._out = collections.deque()      # lines the caller has not read yet
        self._partial = bytearray()          # characters of the line being received
        self._lines = collections.deque()    # complete lines waiting to be executed
        self._plan = collections.deque()     # queued motion
        self._clock = time.monotonic()
        self.settings = dict(SETTINGS)
        self.state = 'Alarm'                 # homing is enabled, so GRBL powers up locked
        # Where the carriage happens to be at power-up; homing finds the switches from here.
        self.mpos = [-250.0, 0.0, -170.0]
        self.offset = [0.0, 0.0, 0.0]        # G92: work = machine - offset
        self.feed = 0.0                      # current speed, for status reports
        self.feed_word = 0.0                 # modal F word
        self.spindle = 0.0                   # spindle speed now (0 = off)
        self.speed_word = 0.0                # modal S word
        self._say("Grbl 1.1h ['$' for help]", "[MSG:'$H'|'$X' to unlock]")

    # -- the serial.Serial surface the repo touches ---------------------------------------
    def readline(self):
        deadline = time.monotonic() + self.timeout
        while True:
            with self._lock:
                self._advance()
                if self._out:
                    return self._out.popleft()
            if time.monotonic() >= deadline:
                return b''
            time.sleep(0.002)

    def write(self, data):
        with self._lock:
            self._advance()
            for byte in bytes(data):
                if byte == 0x3F:            # ?
                    self._say(self._status())
                elif byte == 0x21:          # ! feed hold
                    if self.state in ('Idle', 'Run'):
                        self.state = 'Hold:0'
                elif byte == 0x7E:          # ~ resume
                    if self.state.startswith('Hold'):
                        self.state = 'Run' if self._plan else 'Idle'
                elif byte == 0x18:          # Ctrl-X soft reset
                    self._reset()
                elif byte >= 0x80:          # GRBL discards extended characters (e.g. a file's BOM)
                    continue
                elif byte in (0x0A, 0x0D):
                    if byte == 0x0A:
                        self._lines.append(self._partial.decode().strip().upper())
                        self._partial.clear()
                else:
                    self._partial.append(byte)
            self._advance()
        return len(data)

    def flush(self):
        pass

    def reset_input_buffer(self):
        with self._lock:
            self._out.clear()

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- the pretend machine ---------------------------------------------------------------
    def surface(self, x):
        """Blade edge height in work Z at work X, or None beyond either end of the blade."""
        low, high = self.blade_mm
        if not low <= x <= high:
            return None
        middle = low + 0.45 * (high - low)
        reach = max(middle - low, high - middle)
        # Inside the 4 mm probing window, and never steeper than the fit's 0.05 mm
        # neighbour rule allows at 1 mm spacing.
        return 0.8 + min(2.4, 0.015 * reach) * ((x - middle) / reach) ** 2

    def _work(self):
        return [m - o for m, o in zip(self.mpos, self.offset)]

    def _touching(self):
        x, _, z = self._work()
        height = self.surface(x)
        return height is not None and z >= height - 1e-6

    def _say(self, *lines):
        self._out.extend((line + '\r\n').encode() for line in lines)

    def _status(self):
        x, y, z = self.mpos
        return (f'<{self.state}|MPos:{x:.3f},{y:.3f},{z:.3f}|FS:{self.feed:.0f},{self.spindle:.0f}'
                + ('|Pn:P' if self._touching() else '') + '>')

    def _reset(self):
        moving = bool(self._plan) and not self.state.startswith('Hold')
        self._plan.clear()
        self._lines.clear()
        self._partial.clear()
        self.offset = [0.0, 0.0, 0.0]
        self.spindle = 0.0                   # a soft reset switches the spindle off
        self.state = 'Alarm' if moving or self.state == 'Alarm' else 'Idle'
        self._say("Grbl 1.1h ['$' for help]")

    def _duration(self, distance, feed, axis):
        """Seconds for a move that starts and ends at rest (GRBL's trapezoid)."""
        speed = max(feed, 1e-6) / 60
        accel = self.settings[120 + axis]
        if distance < speed * speed / accel:
            return 2 * math.sqrt(distance / accel)
        return distance / speed + speed / accel

    def _queue(self, target, feed, *, then=None, from_rest=None):
        start = self._plan[-1]['target'] if self._plan else list(self.mpos)
        distance = math.dist(start, target)
        axis = 2 if abs(target[2] - start[2]) > abs(target[0] - start[0]) else 0
        if from_rest is None:
            from_rest = not self._plan
        seconds = self._duration(distance, feed, axis) if from_rest else distance * 60 / max(feed, 1e-6)
        self._plan.append({'start': start, 'target': list(target), 'seconds': seconds, 'spent': 0.0,
                           'then': then, 'feed': feed})
        if self.state == 'Idle':
            self.state = 'Run'

    def _advance(self):
        now = time.monotonic()
        budget, self._clock = (now - self._clock) * self.speed, now
        while True:
            if not self.state.startswith('Hold'):
                budget = self._move(budget)
            if not self._plan:
                budget = 0.0   # time spent standing still is not owed to the next move
            if self.state.startswith('Hold') or not self._lines or not self._ready(self._lines[0]):
                return
            self._execute(self._lines.popleft())

    def _ready(self, line):
        """Moves need planner room. Everything else waits for motion to finish, as GRBL
        does for G92, G38, $H and settings."""
        if self.state == 'Alarm':
            return True
        if re.match(r'G0?[01](?![\d.])', line) or re.match(r'[XZ]', line):
            return len(self._plan) < PLANNER_BLOCKS
        return not self._plan

    def _move(self, budget):
        while self._plan and budget > 0:
            move = self._plan[0]
            used = min(budget, move['seconds'] - move['spent'])
            move['spent'] += used
            budget -= used
            done = move['spent'] >= move['seconds'] - 1e-12
            part = 1.0 if done or move['seconds'] <= 0 else move['spent'] / move['seconds']
            self.mpos = [a + (b - a) * part for a, b in zip(move['start'], move['target'])]
            self.feed = 0.0 if done else move['feed']
            if not done:
                break
            self._plan.popleft()
            if move['then']:
                move['then']()
        if not self._plan and self.state in ('Run', 'Home'):
            self.state = 'Idle'
        return budget

    def _execute(self, line):
        if not line:
            return self._say('ok')
        if line.startswith('$'):
            return self._system(line)
        if self.state == 'Alarm':
            return self._say('error:9')
        words = {letter: float(value) for letter, value in re.findall(r'([A-Z])(-?\d*\.?\d+)', line)}
        codes = set(re.findall(r'[GM]\d+(?:\.\d+)?', line))
        if 'F' in words:
            self.feed_word = words['F']
        if 'S' in words:
            self.speed_word = words['S']
        if codes & {'M3', 'M4'}:
            self.spindle = min(self.speed_word, self.settings[30])   # GRBL clamps S to $30
        if codes & {'M5', 'M2', 'M30'}:
            self.spindle = 0.0
        if 'G4' in codes:   # dwell: GRBL answers once the queue has run and the time has passed
            self._plan.append({'start': list(self.mpos), 'target': list(self.mpos),
                               'seconds': words.get('P', 0.0), 'spent': 0.0,
                               'then': lambda: self._say('ok'), 'feed': 0.0})
            self.state = 'Run'
            return None
        feed = self.feed_word
        axes = {index: words[letter] for index, letter in ((0, 'X'), (1, 'Y'), (2, 'Z')) if letter in words}
        if 'G92' in codes:
            for index, value in axes.items():
                self.offset[index] = self.mpos[index] - value
            return self._say('ok')
        if codes & {'G38.2', 'G38.3'}:
            return self._probe(axes, feed)
        if axes:
            if feed <= 0:
                return self._say('error:22')
            target = list(self._plan[-1]['target'] if self._plan else self.mpos)
            for index, value in axes.items():
                target[index] = value + self.offset[index]
            self._queue(target, feed)
        self._say('ok')

    def _probe(self, axes, feed):
        x, _, z = self._work()
        ceiling = axes.get(2, z)
        height = self.surface(x)
        contact = height is not None and height <= ceiling and self._random.random() >= self.miss_rate
        if contact:
            late = self._random.uniform(0.2, 0.5) if self._random.random() < self.late_rate else 0.0
            stop = min(ceiling, height + late + self._random.gauss(0, self.noise_mm))
        else:
            stop = ceiling
        target = [self.mpos[0], self.mpos[1], stop + self.offset[2]]

        def report():
            self._say('[PRB:{:.3f},{:.3f},{:.3f}:{}]'.format(*target, int(contact)), 'ok')

        self._queue(target, feed, then=report, from_rest=True)

    def _system(self, line):
        if line == '$I':
            return self._say('[VER:1.1h.20190830:]', '[OPT:VH,15,128]', 'ok')
        if line == '$$':
            return self._say(*(f'${key}={value:g}' if isinstance(value, int) else f'${key}={value:.3f}'
                               for key, value in sorted(self.settings.items())), 'ok')
        if line == '$X':
            self.state = 'Idle'
            return self._say('[MSG:Caution: Unlocked]', 'ok')
        setting = re.fullmatch(r'\$(\d+)=(-?\d*\.?\d+)', line)
        if setting:
            value = float(setting[2])
            self.settings[int(setting[1])] = int(value) if value.is_integer() else value
            return self._say('ok')
        if line in ('$HX', '$HZ', '$H'):
            for axis in ((2, 0) if line == '$H' else ((0,) if line == '$HX' else (2,))):
                travel = self.settings[130 + axis]
                pulled_off = -travel + self.settings[27]
                target = list(self._plan[-1]['target'] if self._plan else self.mpos)
                target[axis] = pulled_off
                self._queue(target, self.settings[25], from_rest=True)
            self.state = 'Home'
            self._plan[-1]['then'] = lambda: self._say('ok')
            return None
        self._say('error:3')
