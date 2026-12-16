import unittest
import numpy as np
from ..test_orders import candle
from .test_execution import trial
from .execution import plan,source,rise
from .attribution import shapley,serial,digest


class FrozenBook(unittest.TestCase):
    def test_shapley(self):
        q=shapley(2.,1.,9.,4.,0.,.4)
        self.assertAlmostEqual(q['delta'],2.4)
        self.assertEqual(q['order'],-3.)
        self.assertEqual(q['path'],5.)
        self.assertAlmostEqual(q['recovery'],.4)

    def test_replay(self):
        d,top=trial()
        for t in range(52):
            top[t]=[3*t+j for j in range(3)]
            if t%2:candle(d,t,10000,10000,9800,9980)
        a=plan(d,top,'regular')
        s=source(a,rise(a))
        span=(0,d.days-1)
        x,p,base=serial(d,a,s,span,None,0)
        y,q,test=serial(d,a,s,span,None,1)
        self.assertEqual(p,q)
        self.assertAlmostEqual(x[6].sum(),base.nav[-1]-base.nav[0],places=5)
        self.assertAlmostEqual(y[7].sum(),test.nav[-1]-test.nav[0],places=5)
        self.assertGreaterEqual(len(y[0]),len(x[0]))
        self.assertGreater(digest(x,span)['skipped'],0)
