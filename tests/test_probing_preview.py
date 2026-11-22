import unittest
import tempfile
from pathlib import Path
from argparse import Namespace
from unittest.mock import MagicMock, patch

import main2
import numpy as np
from experiments.probing_workflow import ProbedBlade


class CuttingPassTests(unittest.TestCase):
    def job(self, directory):
        controller = MagicMock()
        controller.status.return_value = ('Idle', {})
        controller.command.return_value = ['$130=450', '$132=100', '$27=1']
        args = Namespace(x_position=320, x_feed=400, probe_feed=145,
                         travel_feed=300, cut_feed=280, z_start=0)
        return ProbedBlade(controller, np.empty((0, 2)), {},
                           np.array([[283., 6.], [282., 6.2]]),
                           Path(directory) / 'blade.gcode', Path(directory) / 'points.csv', args)

    def test_three_shifted_passes_reverse_at_shared_endpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            job = self.job(directory)
            job.send_gcode(pass_count=3)
            self.assertEqual(job.controller.run_file.call_count, 3)
            cuts = [call for call in job.controller.run_file.call_args_list if '_pass_' in call.args[0].name]
            for index, call in enumerate(cuts):
                text = call.args[0].read_text()
                endpoints = [(282, 6.2), (283, 6)]
                if index % 2:
                    endpoints.reverse()
                self.assertEqual([line for line in text.splitlines() if line.startswith('G1 ')],
                                 [f'G1 X{x:.4f} Z{z + index * 0.05:.4f}' for x, z in endpoints])
            moves = job.controller.move.call_args_list
            self.assertEqual([call.kwargs['x'] for call in moves if 'x' in call.kwargs], [282])
            np.testing.assert_allclose([call.kwargs['z'] for call in moves[1:]],
                                       [6.2, 6.05, 6.3, 0])
            np.testing.assert_array_equal(job.path, [[283, 6], [282, 6.2]])

    def test_all_passes_checked_before_any_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            job = self.job(directory)
            job.path[:, 1] = 97.95  # Base fits; subsequent passes exceed limit 98.
            with self.assertRaises(ValueError):
                job.send_gcode(pass_count=3)
            job.controller.move.assert_not_called()
            job.controller.run_file.assert_not_called()


class PreviewTests(unittest.TestCase):
    def run_main(self, answers):
        job = MagicMock()
        events = []
        job.send_gcode.side_effect = lambda **kwargs: events.append('cut')
        replies = iter(answers)

        def answer(prompt):
            events.append('prompt')
            return next(replies)

        with patch.object(main2, 'run_probing_workflow') as workflow, \
                patch.object(main2, 'plot_probe_fit', side_effect=lambda *args: events.append('plot')), \
                patch('builtins.input', side_effect=answer):
            workflow.return_value.__enter__.return_value = job
            main2.main()
        return job, events

    def test_yes_previews_then_prompts_then_cuts(self):
        job, events = self.run_main(['Y', '4'])
        self.assertEqual(events, ['plot', 'prompt', 'prompt', 'cut'])
        job.send_gcode.assert_called_once_with(pass_count=4)

    def test_no_does_not_cut(self):
        job, events = self.run_main(['n'])
        self.assertEqual(events, ['plot', 'prompt'])
        job.send_gcode.assert_not_called()

    def test_invalid_answer_requires_valid_response(self):
        job, events = self.run_main(['maybe', 'no'])
        self.assertEqual(events, ['plot', 'prompt', 'prompt'])
        job.send_gcode.assert_not_called()

    def test_enter_accepts_y_default(self):
        job, _ = self.run_main(['', '1'])
        job.send_gcode.assert_called_once_with(pass_count=1)

    def test_invalid_pass_counts_are_reprompted(self):
        job, _ = self.run_main(['y', '0', '-1', '1.5', 'abc', '5'])
        job.send_gcode.assert_called_once_with(pass_count=5)

    def test_selected_number_of_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            job = CuttingPassTests().job(directory)
            job.send_gcode(pass_count=4)
            self.assertEqual(job.controller.run_file.call_count, 4)
            last_file = job.controller.run_file.call_args.args[0]
            self.assertIn('G1 X283.0000 Z6.1500', last_file.read_text())


if __name__ == '__main__':
    unittest.main()
