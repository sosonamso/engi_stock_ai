import unittest
import numpy as np

from .overlap import isolated, partition


class DateOverlap(unittest.TestCase):
    def test_mutually_exclusive_on_allowed_days(self):
        v = np.array([1, 1, 1, 1, 0], bool)
        a = np.array([1, 1, 0, 0, 1], bool)
        b = np.array([1, 0, 1, 0, 1], bool)
        p = partition(v, a, b)
        for j, k in enumerate(['both','aiOnly','breadthOnly','neither']):
            self.assertEqual(list(np.flatnonzero(p[k])), [j])

    def test_first_signal_per_twenty_session_horizon(self):
        signal = np.isin(np.arange(70), [1,3,20,21,22,40,43,44,69])
        self.assertEqual(list(np.flatnonzero(isolated(signal))), [1,21,43,69])
        np.testing.assert_array_equal(isolated(signal[:44]), isolated(signal)[:44])
