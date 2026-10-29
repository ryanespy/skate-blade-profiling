import unittest
from unittest.mock import patch

import numpy as np

from src import line_smoothing


class LineSmoothingTests(unittest.TestCase):
    def test_tolerance_and_reduced_bending(self):
        x = np.linspace(0, 100, 45)
        z = 0.001 * (x - 50) ** 2 + 0.03 * np.sin(2 * x)
        points = np.column_stack((x, z))
        smooth = line_smoothing.fit_blade_profile(points)
        with patch.object(line_smoothing, 'SMOOTHING_TOLERANCE_MM', 0):
            exact = line_smoothing.fit_blade_profile(points)
        self.assertLessEqual(smooth['fit_quality']['max_absolute_error_mm'], 0.05 + 1e-12)
        np.testing.assert_allclose(exact['predicted_points_mm'], points)
        sample = np.linspace(0, 100, 10000)
        self.assertLess(np.sum(smooth['spline'](sample, 2) ** 2),
                        np.sum(exact['spline'](sample, 2) ** 2))
        for section in smooth['sections']:
            width = np.diff(section['x_bounds_mm'])[0]
            self.assertAlmostEqual(np.polyval(section['coefficients'], width),
                                   section['end_point_mm'][1])

    def test_straight_line_is_preserved(self):
        x = np.array([0., 1., 4., 10., 20.])
        points = np.column_stack((x, 2 * x + 3))
        result = line_smoothing.fit_blade_profile(points)
        np.testing.assert_allclose(result['predicted_points_mm'], points, atol=1e-10)

    def test_invalid_inputs(self):
        for points in (np.zeros((5, 2)), [[0, 1], [1, np.nan]], [1, 2, 3]):
            with self.assertRaises(ValueError):
                line_smoothing.fit_blade_profile(points)


if __name__ == '__main__':
    unittest.main()
