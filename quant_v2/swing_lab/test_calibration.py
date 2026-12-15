import unittest
import numpy as np

from .calibration import forecast, shifted, transform


class Calibration(unittest.TestCase):
    def test_intercept_and_order(self):
        a = np.arange(100)[:, None]
        p = forecast(a, (a[:, 0] >= 60)*1., a, True)
        self.assertAlmostEqual(p.mean(), .4)
        self.assertTrue((np.diff(p) > 0).all())
        q = forecast(a*0, .001*a[:, 0], a[:1], False)
        self.assertAlmostEqual(q.item(), .0495)

    def test_unobserved_future_is_ignored(self):
        rng = np.random.default_rng(216)
        pred = rng.uniform(.03, .7, (600, 4))
        simple = rng.normal(size=(600, 3))
        y = rng.normal(0., .09, len(pred))
        past = np.arange(len(y)) < 400
        before = transform(pred, simple, y, past, ~past)
        y[~past] = np.nan
        after = transform(pred, simple, y, past, ~past)
        for k in before:
            np.testing.assert_array_equal(before[k], after[k])
        self.assertTrue(np.all(after['scaled'][:, 1:3] > 0))

    def test_rotation_keeps_annual_frequency_and_eligible_clustering(self):
        g = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1], bool)
        groups = [np.array([0,2,3,4,5]), np.array([7,8,9,10,11])]
        a = shifted(g, groups, np.random.default_rng(99))
        self.assertEqual(g.sum(), a.sum())
        for i in groups:
            self.assertTrue(any(np.array_equal(a[i], np.roll(g[i], k)) for k in range(len(i))))
