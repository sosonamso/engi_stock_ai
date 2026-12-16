import unittest
import numpy as np
from .test_events import quotes,one
from .patience import wait,delayed
from ..data import L,C,H,VOL


class Patience(unittest.TestCase):
    def test_higher_low(self):
        db,e = quotes(),one()
        db.tape[71:73,L] = [96,98]
        db.tape[72,C] = 101
        v = wait(db,e,'higher')
        self.assertEqual(v.t.tolist(),[72])
        first = delayed(db,v)
        db.tape[73:77,L] = 1
        again = delayed(db,wait(db,e,'higher'))
        for x,y in zip(first,again):
            np.testing.assert_array_equal(x,y)
        db.tape[71,C] = 92.
        self.assertEqual(len(wait(db,e,'higher')),0)

    def test_dry_and_cancel(self):
        db,e = quotes(),one()
        db.x[:,32] = .04
        self.assertEqual(len(wait(db,e,'dry')),0)
        db.tape[70:75,VOL] = 200
        self.assertEqual(wait(db,e,'dry').t.tolist(),[72])
        self.assertEqual(wait(db,e,'pause').t.tolist(),[73])
        db.tape[71,C] = e.peak[0]
        self.assertEqual(len(wait(db,e,'dry')),0)
