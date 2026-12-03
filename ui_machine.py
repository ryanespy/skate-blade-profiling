"""Runs the repo's own probe-and-cut routine with the touchscreen standing in for the plot
window and the keyboard.

Nothing in the repo is edited. main_vFinal.probe_and_cut() is called exactly as `python
main_vFinal.py` calls it, so the wheel offsets and feeds are still set in that one place.
While it runs, three things it reaches for are answered by the screen instead:

    plot_probe_fit(points, fit)           -> the points and fitted curve go to REVIEW THE PROFILE
    input('Execute ... path? [Y/n]: ')    -> waits for START GRINDING on SELECT CYCLES ('n' if the operator leaves)
    input('How many cutting passes? ...') -> the number chosen on SELECT CYCLES
    ProbedBlade.send_gcode(...)           -> also given the wheel speed, feed and depth per
                                             cycle chosen on CHECK THE WHEEL

and ProbeController is subclassed so every probe touch and every grinding pass is reported
as it happens, and so STOP can cut the conversation with GRBL off.
"""
import importlib
import os
import re
import sys
from pathlib import Path

# -- Settings -------------------------------------------------------------------------------
SERIAL_PORT = '/dev/ttyACM0'              # the Uno on the Pi (it was COM5 on the Windows laptop)
ENTRY = ('main_vFinal', 'probe_and_cut')  # module and function to run for one sharpening
WORKFLOW_ARGS = []                        # extra options for run_probing_workflow,
#                                           e.g. ['--x-position', '320', '--x-end', '60']
EXPECTED_SCAN_MM = 250                    # only scales the progress dots while probing
TOE_AT_HIGH_X = True                      # the screen draws the toe on the left; set False if
#                                           the reviewed curve comes out mirrored
# ProbedBlade.send_gcode() cuts each pass one depth step deeper than the one before, so N
# cycles feed (N - 1) x depth into the blade. These limits are what the cycles screen offers.
PASSES = {'min': 1, 'max': 20, 'default': 5}
# What CHECK THE WHEEL offers. The operator's last choice is remembered on the screen; the
# server refuses anything outside these limits. PLACEHOLDERS: set them for your grinder.
CUT_SETTINGS = {
    'rpm':   {'min': 1000, 'max': 3000, 'step': 100,  'default': 3000},  # grinding wheel speed
    'feed':  {'min': 100,  'max': 1000, 'step': 50,   'default': 500},   # cutting feed, mm/min
    'depth': {'min': 0.01, 'max': 0.10, 'step': 0.01, 'default': 0.05},  # extra depth per cycle, mm
}
# GRBL sets spindle speed as a fraction of $30: S{rpm} gives rpm / $30 of full output. This
# is written to $30 before every cut, so it must be what the grinder actually turns at full
# output (measure it with a tachometer). It must be at least CUT_SETTINGS['rpm']['max'].
# 3000 = the 140 W motor's rated speed, so S3000 is 100% output (the motor's maximum).
SPINDLE_FULL_SPEED_RPM = 3000
SPINUP_S = 3.0        # wait after M3 before the wheel touches the blade
# The on-screen STOP always halts GRBL (feed hold + soft reset, which also turns the spindle
# output off). To also cut motor power, wire a relay coil to a Pi GPIO pin, with its contacts
# in series with the physical e-stop on the motor/grinder supply, and give the pin here.
# The relay is held on while the server runs, so the machine loses power if the Pi does.
POWER_RELAY_PIN = None          # BCM pin number, e.g. 17; None = no relay fitted
POWER_RELAY_ACTIVE_HIGH = True  # False if the relay board switches on when the pin is low
# --------------------------------------------------------------------------------------------

_relay = None          # gpiozero OutputDevice once setup_power() has run with a pin set


def setup_power(simulate):
    """Switch motor power on through the relay at server start. Simulated runs leave it alone."""
    global _relay
    if POWER_RELAY_PIN is None:
        print('[ui] no power relay fitted: STOP halts GRBL but cannot cut motor power')
        return
    if simulate:
        print(f'[ui] simulated run: power relay on GPIO {POWER_RELAY_PIN} left alone')
        return
    from gpiozero import OutputDevice   # on Raspberry Pi OS by default
    _relay = OutputDevice(POWER_RELAY_PIN, active_high=POWER_RELAY_ACTIVE_HIGH, initial_value=True)
    print(f'[ui] motor power relay on GPIO {POWER_RELAY_PIN}: ON')


def cut_power():
    if _relay is not None:
        _relay.off()
    print('[ui] STOP: motor power relay OFF' if _relay is not None else
          '[ui] STOP: no power relay to switch off')


def restore_power():
    if _relay is not None:
        _relay.on()
        print('[ui] motor power relay ON')

_session = None        # the sharpening now running; set by run()
_installed = None      # (entry module, workflow module, the repo's own connect())


class _StopGuard:
    """Sits between the repo's controller and the serial port. Once the operator has pressed
    STOP or CANCEL nothing passes except GRBL's feed hold and soft reset (which also stops the
    grinder), so no further motion command can reach the machine and the routine unwinds at
    its next read."""

    def __init__(self, stream, session):
        self._stream, self._session = stream, session

    def readline(self):
        self._session.check()
        line = self._stream.readline()
        self._session.check()
        return line

    def write(self, data):
        if data not in (b'!', b'\x18'):
            self._session.check()
        return self._stream.write(data)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _install():
    """Import the repo and put the screen's hooks in place. Done once per server run."""
    global _installed
    if _installed:
        return _installed
    os.environ.setdefault('MPLBACKEND', 'Agg')   # the entry module imports pyplot; never open a window
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    entry = importlib.import_module(ENTRY[0])
    workflow = importlib.import_module('experiments.probing_workflow')
    for name in ('plot_probe_fit', ENTRY[1]):
        if not hasattr(entry, name):
            raise RuntimeError(f'{ENTRY[0]}.py has no {name}(); update ENTRY and the hooks in ui_machine.py.')

    class UiController(workflow.ProbeController):
        def __init__(self, stream, log_path=None):
            self.session = _session
            super().__init__(_StopGuard(stream, self.session), log_path=log_path)
            self._pass = None
            self.session.bind(self)

        def command(self, command, timeout=15):
            replies = super().command(command, timeout)
            if command.startswith('G38'):
                for reply in replies:
                    if reply.startswith('[PRB:'):
                        position, hit = reply[5:-1].rsplit(':', 1)
                        self.session.touch(float(position.split(',')[0]), hit == '1')
            elif self._pass:
                x = re.match(r'G1 X(-?[\d.]+)', command)
                if x:
                    cut = self._pass
                    cut['sent'] += 1
                    along = (float(x[1]) - cut['low']) / ((cut['high'] - cut['low']) or 1.0)
                    self.session.pass_progress(cut['sent'] / cut['lines'],
                                               1.0 - along if TOE_AT_HIGH_X else along)
            return replies

        def run_file(self, path, timeout=600, **options):
            # send_gcode() writes one file per pass, blade_profile_pass_N.gcode, and runs them in turn.
            number = re.search(r'_pass_(\d+)\.gcode$', Path(path).name)
            xs = [float(x) for x in re.findall(r'^G1 X(-?[\d.]+)', Path(path).read_text(), re.M)] if number else []
            if not xs:
                return super().run_file(path, timeout, **options)
            self._pass = {'low': min(xs), 'high': max(xs), 'lines': len(xs), 'sent': 0}
            self.session.pass_started(int(number[1]))
            try:
                super().run_file(path, timeout, **options)
            finally:
                self._pass = None
            self.session.pass_done(int(number[1]))

    def show_profile(points, fit):
        # Probe coordinates, before the wheel offset: the measured edge and the spline through it.
        sign = -1.0 if TOE_AT_HIGH_X else 1.0
        measured = sorted((sign * float(x), float(z), not bool(dropped))
                          for (x, z), dropped in zip(points, fit['outlier_mask']))
        curve = sorted((sign * float(x), float(z)) for x, z in fit['path_points_mm'])
        keep = max(1, len(curve) // 400)
        curve = curve[::keep] + ([curve[-1]] if (len(curve) - 1) % keep else [])
        _session.profile_ready(
            points=[{'x': x, 'z': z, 'used': used} for x, z, used in measured],
            curve=[{'x': x, 'z': z} for x, z in curve],
            length_mm=measured[-1][0] - measured[0][0],
            rmse_mm=float(fit['fit_quality']['rmse_mm']))

    def answer(prompt=''):
        question = str(prompt).lower()
        if '[y/n]' in question:
            if not _session.has_profile:
                raise RuntimeError('The machine code asked to cut before it showed a profile.')
            return 'n' if _session.wait_for_operator() is None else 'y'
        if 'pass' in question and _session.take_pass_question():
            return str(_session.passes_total)
        raise RuntimeError('The machine code asked something the screen cannot answer: '
                           + str(prompt).strip())

    original_send = workflow.ProbedBlade.send_gcode

    def send_with_screen_settings(blade, *, pass_count, **options):
        # The feed, depth and wheel speed picked on CHECK THE WHEEL replace main_vFinal's.
        if SPINDLE_FULL_SPEED_RPM < CUT_SETTINGS['rpm']['max']:
            raise RuntimeError('SPINDLE_FULL_SPEED_RPM in ui_machine.py is below the highest '
                               'wheel speed the screen offers.')
        cut = _session.cut
        blade.controller.command(f'$30={SPINDLE_FULL_SPEED_RPM:g}')
        options.update(cut_feed=cut['feed'], depth_per_pass_mm=cut['depth'],
                       spindle_rpm=cut['rpm'], spinup_s=SPINUP_S)
        return original_send(blade, pass_count=pass_count, **options)

    entry.plot_probe_fit = show_profile
    entry.input = answer                     # shadows the builtin inside that module only
    workflow.ProbeController = UiController
    workflow.ProbedBlade.send_gcode = send_with_screen_settings
    _installed = (entry, workflow, workflow.connect)
    return _installed


def run(session, *, simulate=None):
    """One whole sharpening: home, probe, wait for the operator, grind. Blocks until it is
    over; ui_server calls it on the session's own thread. `simulate` is None for the real
    machine, or {'speed': .., 'blade_mm': ..} for the pretend controller."""
    global _session
    entry, workflow, real_connect = _install()
    _session = session
    session.expected_mm = EXPECTED_SCAN_MM
    if simulate is None:
        workflow.connect = real_connect
    else:
        from ui_sim_grbl import FakeGrbl
        length = simulate.get('blade_mm') or EXPECTED_SCAN_MM
        session.expected_mm = length
        workflow.connect = lambda port, baud=115200: FakeGrbl(
            blade_mm=(max(3.0, 320.0 - length), 330.0), speed=simulate.get('speed', 1.0))
    # run_probing_workflow() reads its options from the command line.
    sys.argv = ['sharpener-ui', '--port', SERIAL_PORT, *map(str, WORKFLOW_ARGS)]
    getattr(entry, ENTRY[1])()
