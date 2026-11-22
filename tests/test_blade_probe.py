import csv
import tempfile
import unittest
import itertools
from unittest.mock import patch
from pathlib import Path

from experiments.blade_probe import ProbeController, probe_blade


class FakeSerial:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.writes = []

    def readline(self):
        return next(self.chunks, b'')

    def write(self, data):
        self.writes.append(data)

    def flush(self):
        pass


class StatusTests(unittest.TestCase):
    def test_homing_feed_overrides_are_sent_without_editing_file(self):
        controller = ProbeController(FakeSerial([]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'homing.gcode'
            original = '$24=30\n$25=100\n$HZ\n$HX\n'
            path.write_text(original)
            with patch.object(controller, 'command') as command, patch.object(controller, 'wait_idle'):
                controller.run_file(path, setting_overrides={'$24': 530, '$25': 600})
                self.assertEqual([call.args[0] for call in command.call_args_list],
                                 ['$24=530', '$25=600', '$HZ', '$HX'])
            self.assertEqual(path.read_text(), original)

    def test_fragmented_run_status(self):
        controller = ProbeController(FakeSerial([b'<Ru', b'n|MPos:0,0,0>\r\n']))
        self.assertEqual(controller.status()[0], 'Run')

    def test_malformed_status_is_not_accepted_as_motion_state(self):
        controller = ProbeController(FakeSerial([b'<Ru|MPos:0,0,0>\n', b'<Idle|MPos:0,0,0>\n']))
        self.assertEqual(controller.status()[0], 'Idle')

    def test_hold_still_stops_motion_wait(self):
        controller = ProbeController(FakeSerial([b'<Hold:0|MPos:0,0,0>\n']))
        with self.assertRaisesRegex(RuntimeError, 'Hold:0'):
            controller.wait_idle(5)

    def test_alarm_is_not_ignored(self):
        controller = ProbeController(FakeSerial([b'ALARM:1\n']))
        with self.assertRaisesRegex(RuntimeError, 'ALARM:1'):
            controller.status()

    def test_fragmented_acknowledgment(self):
        controller = ProbeController(FakeSerial([b'o', b'k\r\n']))
        self.assertEqual(controller.command('G90'), ['ok'])

    def test_waiting_command_queries_status_without_resending_motion(self):
        stream = FakeSerial([b''] * 8 + [b'<Run|MPos:1,0,0>\n', b'ok\n'])
        controller = ProbeController(stream)
        with patch('experiments.blade_probe.time.monotonic', side_effect=itertools.count(0, 0.2)):
            controller.command('G1 X1', timeout=10)
        self.assertIn(b'?', stream.writes)
        self.assertEqual(stream.writes.count(b'G1 X1\n'), 1)

    def test_ack_timeout_reports_last_status(self):
        controller = ProbeController(FakeSerial([b'<Idle|MPos:1,0,0>\n']))
        with patch('experiments.blade_probe.time.monotonic', side_effect=itertools.count(0, 0.2)):
            with self.assertRaisesRegex(TimeoutError, 'last status: <Idle'):
                controller.command('G1 X1', timeout=2)

    def test_hold_while_waiting_for_ack_stops_sender(self):
        controller = ProbeController(FakeSerial([b'<Hold:0|MPos:1,0,0>\n']))
        with self.assertRaisesRegex(RuntimeError, 'controller stopped'):
            controller.command('G1 X1')


class FakeController:
    def __init__(self, results):
        self.results = iter(results)
        self.x, self.z = 0.0, 0.0
        self.moves, self.commands = [], []
        self.touching = False

    def command(self, command, timeout=15):
        self.commands.append(command)
        if command == '$$':
            return ['$23=5', '$27=1', '$130=500', '$132=100', 'ok']
        if command.startswith('G38.3'):
            z = next(self.results)
            contact = z is not None
            self.z = z if contact else float(command.split('Z')[1].split()[0])
            return [f'[PRB:{self.x - 100},0,{self.z - 50}:{int(contact)}]', 'ok']
        return ['ok']

    def wait_idle(self, timeout):
        return {'MPos': f'{self.x - 100},0,{self.z - 50}', 'Pn': 'P' if self.touching else ''}

    def move(self, *, feed, timeout, x=None, z=None):
        if x is not None:
            self.x = x
        if z is not None:
            self.z = z
        self.moves.append((x, z))


class ProbeTests(unittest.TestCase):
    def run_probe(self, machine, path, **kwargs):
        return probe_blade(machine, x_position=200, z_start=0, probe_direction=1,
                           csv_path=path, **kwargs)

    def test_coordinates_retraction_and_three_misses(self):
        machine = FakeController([3.5, None, 3.75, None, None, None])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'probe.csv'
            points = self.run_probe(machine, path)
            self.assertEqual(points, [(198, 3.75), (200, 3.5)])
            x_moves = [x for x, z in machine.moves if x is not None]
            self.assertEqual(x_moves, [200, 199, 198, 197, 196, 195])
            self.assertEqual([z for x, z in machine.moves if z is not None],
                             [0, 1.5, 1.5, 1.75, 1.75, 1.75, 1.75, 0])
            self.assertEqual(machine.z, 0)
            probes = [c for c in machine.commands if c.startswith('G38.3')]
            self.assertEqual(len(probes), 6)
            self.assertEqual([float(command.split()[1][1:]) for command in probes],
                             [4.0] * 6)
            with path.open() as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows[0], ['x_mm', 'z_mm'])
            self.assertEqual(len(rows), 3)

    def test_x_boundary_stops_scan(self):
        machine = FakeController([0.75, 0.8])
        with tempfile.TemporaryDirectory() as directory:
            points = self.run_probe(machine, Path(directory) / 'probe.csv', x_end=199)
        self.assertEqual(len(points), 2)
        self.assertEqual(machine.x, 199)

    def test_positive_x_scan_range_is_rejected(self):
        machine = FakeController([])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self.run_probe(machine, Path(directory) / 'probe.csv', x_end=201)
        self.assertEqual(machine.moves, [])

    def test_contact_before_positioning_prevents_movement(self):
        machine = FakeController([])
        machine.touching = True
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'already touching'):
                self.run_probe(machine, Path(directory) / 'probe.csv')
        self.assertEqual(machine.moves, [])

    def test_invalid_z_range_prevents_movement(self):
        machine = FakeController([])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                probe_blade(machine, x_position=200, z_start=0, probe_direction=-1,
                            csv_path=Path(directory) / 'probe.csv')
        self.assertEqual(machine.moves, [])

    def test_start_above_absolute_ceiling_is_rejected(self):
        machine = FakeController([])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                probe_blade(machine, x_position=200, z_start=6, probe_direction=1,
                            csv_path=Path(directory) / 'probe.csv')
        self.assertEqual(machine.moves, [])


if __name__ == '__main__':
    unittest.main()


