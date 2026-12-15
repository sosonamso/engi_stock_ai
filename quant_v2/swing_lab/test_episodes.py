import unittest
from types import SimpleNamespace

import numpy as np

from .episodes import clusters, controls, decompose


class Episodes(unittest.TestCase):
    def test_partition_retains_entire_equity_path(self):
        ix = np.isin(np.arange(100), [1, 20, 39, 59, 79])
        self.assertEqual([a.tolist() for a in clusters(ix)], [[1,20,39], [59], [79]])
        a = np.zeros(100)
        a[[10,61,91]] = [.3, -.1, .2]
        r = decompose(ix, SimpleNamespace(nav=np.array([1.,np.prod(1+a)]), series=lambda:a))
        self.assertEqual(r['positive'], 2)
        self.assertAlmostEqual(r['noTwo'], -10.)
        self.assertAlmostEqual(r['noBest'], 8.)

    def test_match_excludes_entire_top_ten(self):
        y = np.zeros(100)
        y[:10] = 2.
        y[10:20] = 1.
        x = np.arange(100)
        got = controls(y, x, x, np.arange(10), np.arange(8))
        self.assertAlmostEqual(got[2], 1.)
        self.assertAlmostEqual(got[4], 1.)
        y[1] = np.nan
        self.assertIsNone(controls(y, x, x, np.arange(10), np.arange(8)))
