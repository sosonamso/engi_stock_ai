import unittest
import numpy as np
from ...data import HOLD
from .timing import mature


class Decisions(unittest.TestCase):
    def test_preceding(self):
        t=np.array([1,2,3,4,100])
        x=mature(t,t/100.,150,2,min_days=1)
        self.assertEqual(x[1+HOLD],0.)
        self.assertAlmostEqual(x[1+HOLD+1],.01)
        self.assertAlmostEqual(x[2+HOLD+1],.015)
        self.assertAlmostEqual(x[4+HOLD+1],.035)
        self.assertEqual(x[4+HOLD+3],0.)

    def test_no_instant_winner(self):
        t=np.arange(250)
        r=np.sin(t)
        g=mature(t,r,270,126)
        h=mature(t,r+(t>=100)*1000.,270,126)
        np.testing.assert_array_equal(g[:101+HOLD],h[:101+HOLD])
        self.assertGreater(h[101+HOLD],g[101+HOLD])

    def test_cluster(self):
        t=np.array([2,2,2,5])
        r=np.array([0.,2.,4.,10.])
        x=mature(t,r,70,10,min_days=2)
        self.assertEqual(x[HOLD+5],0.)
        self.assertAlmostEqual(x[HOLD+6],6.)
