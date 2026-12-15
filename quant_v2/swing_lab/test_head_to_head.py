from types import SimpleNamespace
import unittest
import numpy as np
from .head_to_head import filters,prior_budget,FRESH,SEEDS


class TimingComparison(unittest.TestCase):
    def test_prior_only_threshold(self):
        rng = np.random.default_rng(29)
        yr = np.repeat(np.arange(2016,2027),40)
        a = rng.random(len(yr))
        b = rng.random(len(yr))
        base = prior_budget(yr,a,b)
        a[yr>=2021] = 1.
        b[201:] = 1.
        np.testing.assert_array_equal(prior_budget(yr,a,b)[:201],base[:201])
        self.assertFalse(base[yr<2019].any())
        self.assertFalse(prior_budget(yr,a*0,b).any())
        self.assertFalse(set(FRESH).intersection(SEEDS))

    def test_intersection_on_exact_same_dates(self):
        db = SimpleNamespace(days=120,year=np.repeat(np.arange(2016,2022),20))
        t = np.arange(0,120,2)
        a = np.tile([.6,.1,.8],20)
        b = np.tile([.6,.6,.3],20)
        flags = filters(db,t,dict(mlp=a,lstm=b))
        counts = sum(flags[k].astype(int)for k in ['both','mlpOnly','lstmOnly'])
        np.testing.assert_array_equal(counts,flags['either'])
        self.assertEqual(flags['both'].sum(),20)
        self.assertEqual(flags['lstmSolo'].sum(),6)
