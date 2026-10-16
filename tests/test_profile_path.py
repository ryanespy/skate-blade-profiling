import unittest
import numpy as np
from src.profile_path import fit_blade_profile


def synthetic_profile(inches, transitions, sign=1):
    radii = np.array(inches) * 25.4
    x = np.linspace(0, 240, 241)
    point = np.array([transitions[0], 0.0])
    theta = -0.12
    centers = [point + sign * r * np.array([-np.sin(theta), np.cos(theta)])
               for r in radii[:2]]
    if len(radii) == 3:
        dx = transitions[1] - centers[1][0]
        root = np.sqrt(radii[1] ** 2 - dx ** 2)
        point = np.array([transitions[1], centers[1][1] - sign * root])
        theta = np.arctan2(sign * dx, root)
        centers.append(point + sign * radii[2] * np.array([-np.sin(theta), np.cos(theta)]))
    centers = np.array(centers)
    idx = np.searchsorted(transitions, x, side='right')
    z = centers[idx, 1] - sign * np.sqrt(radii[idx] ** 2 - (x - centers[idx, 0]) ** 2)
    return np.column_stack((x, z))


class ProfileFitTests(unittest.TestCase):
    def test_recovers_exact_transitions_and_tangency(self):
        for radii, transitions, sign in (([12, 63], [100], 1),
                                        ([12, 27, 96], [70, 160], 1),
                                        ([12, 63], [100], -1)):
            with self.subTest(radii=radii, sign=sign):
                points = synthetic_profile(radii, transitions, sign)
                result = fit_blade_profile(points, radii)
                self.assertTrue(result['valid'], result['reasons'])
                np.testing.assert_allclose(result['transition_points_mm'][:, 0], transitions, atol=.1)
                self.assertLess(result['fit_quality']['rmse_mm'], 1e-5)
                self.assertLess(max(result['fit_quality']['tangent_continuity_errors_rad']), 1e-6)

    def test_noise_and_spike_preserve_original(self):
        points = synthetic_profile([12, 63], [100])
        points[:, 1] += np.random.default_rng(3).normal(0, .02, len(points))
        points[120, 1] += 3
        original = points.copy()
        result = fit_blade_profile(points, [12, 63])
        self.assertTrue(result['valid'], result['reasons'])
        np.testing.assert_array_equal(points, original)
        self.assertTrue(result['prepared_data']['suspected_outlier_mask'][120])

    def test_incompatible_shape_is_unreliable(self):
        points = np.column_stack((np.arange(241), 2 * np.sin(np.arange(241) / 12)))
        self.assertFalse(fit_blade_profile(points, [12, 63])['valid'])

    def test_equal_radii_have_ambiguous_transition(self):
        points = synthetic_profile([12, 12], [100])
        result = fit_blade_profile(points, [12, 12])
        self.assertFalse(result['valid'])
        self.assertTrue(any('disagree' in reason for reason in result['reasons']))

    def test_nonfinite_radius_is_rejected(self):
        with self.assertRaises(ValueError):
            fit_blade_profile(synthetic_profile([12, 63], [100]), [12, np.inf])

    def test_generated_arcs_preserve_geometry_and_chord_tolerance(self):
        for radii, transitions, sign in (([12, 63], [100], 1),
                                        ([12, 27, 96], [70, 160], 1),
                                        ([12, 63], [100], -1)):
            with self.subTest(radii=radii, sign=sign):
                measured = synthetic_profile(radii, transitions, sign)
                measured += [1000, 500]
                result = fit_blade_profile(measured, radii, chord_error_mm=.002)
                points = result['profile_points_mm']
                self.assertTrue(result['valid'], result['reasons'])
                self.assertTrue(np.all(np.diff(points[:, 0]) > 0))
                np.testing.assert_allclose(points[[0, -1]], measured[[0, -1]], atol=1e-6)
                for transition in result['transition_points_mm']:
                    self.assertEqual(np.count_nonzero(np.linalg.norm(points - transition, axis=1) < 1e-6), 1)
                for arc in result['arcs']:
                    selected = points[(points[:, 0] >= arc['start_point_mm'][0] - 1e-7)
                                      & (points[:, 0] <= arc['end_point_mm'][0] + 1e-7)]
                    radius = arc['radius_mm']
                    np.testing.assert_allclose(np.linalg.norm(selected - arc['center_mm'], axis=1), radius, atol=1e-6)
                    midpoints = (selected[:-1] + selected[1:]) / 2
                    sagitta = radius - np.linalg.norm(midpoints - arc['center_mm'], axis=1)
                    self.assertLessEqual(sagitta.max(), .002 + 1e-9)
                    self.assertEqual(arc['sweep_direction'], 'counterclockwise' if sign == 1 else 'clockwise')

    def test_unreliable_fit_has_no_generated_path(self):
        points = synthetic_profile([12, 12], [100])
        result = fit_blade_profile(points, [12, 12])
        self.assertFalse(result['valid'])
        self.assertEqual(result['arcs'], [])
        self.assertEqual(result['profile_points_mm'].shape, (0, 2))

    def test_invalid_chord_tolerance_is_rejected(self):
        for tolerance in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                fit_blade_profile(synthetic_profile([12, 63], [100]), [12, 63], chord_error_mm=tolerance)


if __name__ == '__main__':
    unittest.main()
