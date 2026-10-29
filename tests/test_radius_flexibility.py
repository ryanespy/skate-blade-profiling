import unittest

import numpy as np

from src.profile_mapping_no_cv import fit_blade_profile
from test_profile_path import synthetic_profile


class RadiusFlexibilityTests(unittest.TestCase):
    def fit(self, points, radii, **options):
        return fit_blade_profile(
            points, np.asarray(radii) * 25.4,
            measurement_uncertainty_mm=0.005,
            max_transition_uncertainty_mm=1.0,
            bootstrap_samples=30, **options)

    def test_independent_radii_and_fixed_mode(self):
        for nominal, actual, transitions in (
                ([12, 63], [12.36, 61.11], [100]),
                ([12, 27, 96], [12.36, 26.19, 97.92], [70, 160])):
            with self.subTest(nominal=nominal):
                points = synthetic_profile(actual, transitions)
                fixed = self.fit(points, nominal)
                flexible = self.fit(points, nominal, radius_flexible=True)
                np.testing.assert_array_equal(fixed['radii_mm'], np.asarray(nominal) * 25.4)
                np.testing.assert_allclose(flexible['radii_mm'], np.asarray(actual) * 25.4,
                                           rtol=1e-4)
                self.assertLess(flexible['fit_quality']['rmse_mm'], 1e-6)
                self.assertLess(flexible['fit_quality']['rmse_mm'], fixed['fit_quality']['rmse_mm'])

    def test_bounds_and_validation(self):
        points = synthetic_profile([13.2, 56.7], [100])
        result = self.fit(points, [12, 63], radius_flexible=True)
        ratios = result['radii_mm'] / (np.array([12, 63]) * 25.4)
        self.assertTrue(np.all((ratios >= 0.95) & (ratios <= 1.05)))
        for tolerance in (0, 0.009, 1, np.nan):
            with self.assertRaises(ValueError):
                self.fit(points, [12, 63], radius_flexible=True, radius_tolerance=tolerance)


if __name__ == '__main__':
    unittest.main()
