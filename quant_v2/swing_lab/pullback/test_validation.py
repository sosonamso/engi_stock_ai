import unittest
from types import SimpleNamespace
import numpy as np
from .validation import day_bank,shuffled


class Control(unittest.TestCase):
    def test_exact_nomination_counts(self):
        t = np.repeat([2,4,7],[4,1,2])
        selected = [[],[],[1,3],[],[4],[],[],[5]]
        bank = day_bank(SimpleNamespace(days=8),SimpleNamespace(t=t),selected)
        cand = shuffled(bank,8,np.random.default_rng(701))
        self.assertEqual(list(map(len,cand)),list(map(len,selected)))
        for day,picks in enumerate(cand):
            self.assertEqual(len(picks),len(set(picks)))
            self.assertTrue(all(t[j]==day for j in picks))
