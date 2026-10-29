import unittest
from unittest.mock import patch

import numpy as np

from src import raw_line_fit
from test_profile_path import synthetic_profile


class RawLineFitTests(unittest.TestCase):
    def test_recovers_free_radii_and_smooth_joins(self):
        for radii, transitions, direction in (
                ([15, 51], [100], -1),
                ([14, 31, 85], [35, 90], 1)):
            with self.subTest(radii=radii), patch.object(raw_line_fit, 'THREE_RADII', len(radii) == 3):
                points = synthetic_profile(radii, transitions, direction)
                result = raw_line_fit.fit_raw_profile(points)
                np.testing.assert_allclose(result['radii'], np.array(radii) * 25.4, rtol=0.001)
                np.testing.assert_allclose(result['transition_points'][:, 0], transitions, atol=0.05)
                self.assertLess(result['rmse'], 1e-6)
                if len(radii) == 3:
                    self.assertGreater(result['radii'][2], max(result['radii'][:2]))
                    self.assertGreater(result['arc_lengths'][2], sum(result['arc_lengths'][:2]))
                    self.assertGreater(result['section_x_spans'][2], sum(result['section_x_spans'][:2]))
                np.testing.assert_allclose(result['residuals_z'],
                                           points[:, 1] - result['fitted_points'][:, 1], atol=1e-12)
                for i, join in enumerate(result['transition_points']):
                    vectors = join - result['centers'][i:i + 2]
                    lengths = np.linalg.norm(vectors, axis=1)
                    np.testing.assert_allclose(lengths, result['radii'][i:i + 2], rtol=1e-8)
                    np.testing.assert_allclose(vectors[0] / lengths[0], vectors[1] / lengths[1], atol=1e-8)

    def test_invalid_points(self):
        for points in (np.zeros((30, 2)), [[0, 0], [1, np.nan]], np.zeros(30)):
            with self.assertRaises(ValueError):
                raw_line_fit.fit_raw_profile(points)

    def test_single_circle_warns_about_ambiguity(self):
        with patch.object(raw_line_fit, 'THREE_RADII', False):
            result = raw_line_fit.fit_raw_profile(synthetic_profile([30, 30], [100]))
        self.assertLess(result['rmse'], 1e-6)
        self.assertTrue(result['warnings'])


if __name__ == '__main__':
    unittest.main()
