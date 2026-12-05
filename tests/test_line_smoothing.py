import unittest
from unittest.mock import patch

import numpy as np

from src import line_smoothing


class LineSmoothingTests(unittest.TestCase):
    def test_tolerance_and_reduced_bending(self):
        x = np.linspace(0, 100, 45)
        z = 0.0001 * (x - 50) ** 2 + 0.01 * np.sin(2 * x)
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
        points = np.column_stack((x, 0.004 * x + 3))
        result = line_smoothing.fit_blade_profile(points)
        np.testing.assert_allclose(result['predicted_points_mm'], points, atol=1e-10)

    @patch.object(line_smoothing, 'NEIGHBOR_TOLERANCE_MM', 0.05)   # data sized for a 0.05 mm rule
    def test_excludes_spikes_on_either_side_of_both_neighbors(self):
        points = np.column_stack((np.arange(8), [0, 0, 0.1, 0, 0, -0.2, 0, 0]))
        result = line_smoothing.fit_blade_profile(points)
        np.testing.assert_array_equal(result['outlier_mask'],
                                      [False, False, True, False, False, True, False, False])
        np.testing.assert_allclose(result['predicted_points_mm'][:, 1], 0, atol=1e-10)
        np.testing.assert_allclose(result['residuals_z_mm'], points[:, 1], atol=1e-10)

    def test_keeps_one_sided_jump(self):
        result = line_smoothing.fit_blade_profile([[0, 0], [1, 0.05], [2, 0.2], [3, 0.25]])
        self.assertFalse(np.any(result['outlier_mask']))

    def test_ignores_second_neighbors_at_both_ends(self):
        z = [0.075, 1, 0, 0, 1, 0.076]
        result = line_smoothing.fit_blade_profile(np.column_stack((np.arange(len(z)), z)))
        np.testing.assert_array_equal(result['outlier_mask'], [True, True, False, False, True, True])
        np.testing.assert_array_equal(result['path_points_mm'][[0, -1], 0], [2, 3])

    @patch.object(line_smoothing, 'NEIGHBOR_TOLERANCE_MM', 0.05)   # data sized for a 0.05 mm rule
    def test_does_not_skip_an_immediate_neighbor_that_has_support(self):
        points = [[0, 0], [1, 0.08], [2, 0.06], [3, 0.05]]
        result = line_smoothing.fit_blade_profile(points)
        np.testing.assert_array_equal(result['outlier_mask'], [True, False, False, False])

    def test_rejects_fit_when_every_point_is_an_outlier(self):
        with self.assertRaisesRegex(ValueError, 'fewer than two points'):
            line_smoothing.fit_blade_profile([[0, 0], [1, 0.2], [2, 0.4]])

    def test_invalid_inputs(self):
        for points in (np.zeros((5, 2)), [[0, 1], [1, np.nan]], [1, 2, 3]):
            with self.assertRaises(ValueError):
                line_smoothing.fit_blade_profile(points)


if __name__ == '__main__':
    unittest.main()
