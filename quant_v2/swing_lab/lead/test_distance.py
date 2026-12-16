import unittest
import numpy as np
from dataclasses import replace
from .test_paired import mock
from .test_signals import launch
from .signals import leadership,inverse,retests
from .distance import distance_masks,payoff,shuffle,character,summary
from ..pullback.outcomes import play


class Mechanisms(unittest.TestCase):
    def test_frozen(self):
        db=launch()
        tr=leadership(db)
        p=retests(db,tr,inverse(db))
        use=p.masks['quiet']
        e=p.e.subset(use)
        d,x=character(db,p,tr,e,use)
        self.assertAlmostEqual(d[0],126/102-1)
        self.assertAlmostEqual(x[0,7],.7)
        y=distance_masks(np.array([.08,.09,.10]),np.array([True,False,True]))
        self.assertTrue(y['nearAI'][0] and y['farOut'][1] and y['farAI'][2])
        np.testing.assert_array_equal(y['far']|y['near'],True)

    def test_pair(self):
        db,tr,sector,top,e=mock()
        ok=np.ones(len(e),bool)
        x=play(db,e)
        span=(0,129)
        z=payoff(e,x,x,ok,span)
        self.assertEqual(z['delta'],0)
        y=replace(x,net=x.net-.01)
        v=payoff(e,x,y,ok,span)
        self.assertAlmostEqual(v['delta'],-1.)
        self.assertEqual(v['worse'],len(e))
        z=shuffle(db,e,x,np.arange(len(e))%2==0,ok*.08,span,500)
        self.assertEqual(z['movable'],5)
        u=summary(db,e,ok,x,span)
        self.assertIsNone(u['withoutYear'])
