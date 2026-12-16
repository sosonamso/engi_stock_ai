import unittest
from dataclasses import replace
import numpy as np
from ..test_orders import candle
from .test_execution import trial
from .execution import plan
from .replay import comparable
from .placebo import masks,summary
from . import fast


class Checks(unittest.TestCase):
    def test_fixed(self):
        rng=np.random.default_rng(11)
        active=rng.random(1000)<.48
        other=rng.random(1000)<.32
        q=masks(rng,'withinDay',active,other)
        np.testing.assert_array_equal(q.reshape(-1,10).sum(1),active.reshape(-1,10).sum(1))
        self.assertFalse(np.array_equal(q,active))
        day=masks(rng,'days',active,other).reshape(-1,10)
        self.assertTrue((day.all(1)|~day.any(1)).all())
        erased=masks(rng,'fast10',active,other)
        self.assertFalse((~erased&~other).any())
        with self.assertRaises(ValueError):masks(rng,'foo',active,other)

    def test_cohort(self):
        d,top=trial()
        for t in range(d.days):
            top[t]=[t*3+j for j in range(3)]
        candle(d,5,9510,9760,9210,9310)
        candle(d,7,10200,10500,9110,9120,1)
        a=plan(d,top,'regular')
        src=comparable(a,np.ones(len(a.ix),bool))
        for s in src.values():
            arm=replace(s,tag='rsi',queue=[[] for _ in top])
            book=fast.prepare(d,s,arm,50,0)
            for mask in (None,np.arange(len(a.ix))%3!=0):
                self.assertLess(fast.verify(d,s,arm,(3,50),book,mask),.01)
        with self.assertRaises(ValueError):masks(np.random.default_rng(2),'days',np.ones(6),np.zeros(6))
