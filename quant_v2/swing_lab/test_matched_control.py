import unittest
import numpy as np
from .matched_control import dates,roll_pair

class ControlTest(unittest.TestCase):
    def test_year_counts_overlap_and_no_last_date(self):
        years=np.repeat([2024,2025,2026],6)
        top=[[i] if i%4 else [] for i in range(len(years))]
        groups=dates(years,top)
        mask=np.random.default_rng(14).random((len(top),2))>.4
        rng=np.random.default_rng(4)
        for _ in range(30):
            z=roll_pair(mask,groups,rng)
            self.assertFalse(z[-1].any())
            self.assertFalse(z[::4].any())
            for g in groups:
                np.testing.assert_array_equal(mask[g].sum(0),z[g].sum(0))
                self.assertEqual(mask[g].all(1).sum(),z[g].all(1).sum())
                self.assertTrue(any(np.array_equal(z[g],np.roll(mask[g],i,axis=0))
                                    for i in range(len(g))))

    def test_no_eligible_names(self):
        groups=dates(np.full(5,2022),[[],[],[],[],[12]])
        self.assertFalse(roll_pair(np.ones((5,2)),groups,np.random.default_rng(9)).any())
