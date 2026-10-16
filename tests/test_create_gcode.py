import unittest
import numpy as np
from src.create_gcode import create_gcode
from src.clean_data import prepare_raw_points
from src.profile_path import fit_blade_profile
from src.gcode_preview import simulate_gcode
from test_profile_path import synthetic_profile


class GCodeTests(unittest.TestCase):
    def test_fitted_profile_simulates(self):
        measured = synthetic_profile([12, 63], [100])
        geometry = fit_blade_profile(prepare_raw_points(measured), [12, 63])
        gcode = create_gcode(geometry, cutting_depth=.6, pass_depth=.25)
        self.assertIn('G21\nG90', gcode)
        self.assertEqual(gcode.count('; Pass '), 3)
        self.assertIn('G1 Z-0.600000', gcode)
        self.assertTrue(gcode.endswith('G0 Z5.000000\nM5\nM2\n'))
        result = simulate_gcode(gcode, visualize=False)
        self.assertIsNotNone(result)
        self.assertGreater(result[0], 0)

    def test_mapping_precedes_origin(self):
        geometry = {'valid': True, 'profile_points_mm': np.array([[1, 2], [3, 4]])}
        gcode = create_gcode(geometry, axis_mapping=(2, -1), machine_origin=(10, 20))
        self.assertIn('G0 X8.000000 Y21.000000', gcode)
        self.assertIn('G1 X6.000000 Y23.000000', gcode)

    def test_invalid_geometry_and_unsupported_compensation(self):
        with self.assertRaises(ValueError):
            create_gcode({'valid': False})
        geometry = {'valid': True, 'profile_points_mm': np.array([[0, 0], [1, 1]])}
        for arguments in ({'tool_compensation': 1}, {'feed_rate': 0}, {'axis_mapping': (1, 1)}):
            with self.assertRaises(ValueError):
                create_gcode(geometry, **arguments)
