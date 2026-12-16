import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from ..test_orders import candle
from ..opportunity import labels
from ..ledger import original
from .test_score_tape import history
from .score_tape import events
from .score_model import fit,groups,paired,probabilities,mature
from .score_concentration import effective,remove,fresh
from .score_targets import bounded


class TestPoints(unittest.TestCase):
    def test_days_and_blocks(self):
        t=np.array([0,0,0,2,20])
        y=np.array([1,1,1,-8,6.])
        c=np.zeros(5,int)
        n,x=groups(y,c,3,t,1)
        np.testing.assert_equal(n,[3,0,0])
        np.testing.assert_allclose(x[0],[-1/3,2/3,1/3])
        n,x=groups(y,c,3,t,20)
        np.testing.assert_equal(n,[2,0,0])
        np.testing.assert_allclose(x[0],[(6-1.25)/2,.875,.125])

    def test_separate_targets(self):
        truth=np.array([8,-10,0])
        q=np.column_stack((truth,[1,0,0],[0,1,0]))
        v=probabilities(q,truth)
        self.assertEqual(v['brier'],0)
        self.assertEqual(v['brierLoss'],0)
        self.assertEqual(v['rmse'],0)
        self.assertAlmostEqual(v['win'],100/3)

    def test_zero_missing(self):
        q=fit(np.array([1.,-1.,11.]),np.array([0,1,22]),np.array([0,0,1]),np.array([8,8,8]))
        self.assertEqual(q.models['cell'][8,0],0.)
        self.assertEqual(q.n[8],2)
        self.assertEqual(q.days[8],2)
        self.assertEqual(q.blocks[8],1)
        self.assertAlmostEqual(q.models['blend'][8,0],12*5.5/13)
        self.assertAlmostEqual(q.models['blend'][2*11+8,0],5.5)
        self.assertTrue(np.isfinite(q.models['blend']).all())

    def test_january_boundary(self):
        days=['20251228','20251229','20251230','20260102','20260105']
        z=SimpleNamespace(t=np.arange(5),db=SimpleNamespace(dates=days),returns={2:np.ones(5)})
        np.testing.assert_equal(mature(z,2026,2),[True,False,False,False,False])

    def test_prior_clock(self):
        d,mon,p=history()
        p[65,3]=94
        p[86,3]=94
        with patch('swing_lab.conditional.fills.score_concentration.emit') as f:
            fresh(events(d,mon))
            self.assertEqual(f.call_args_list[0].kwargs['n'],2)
            self.assertEqual(f.call_args_list[1].kwargs['n'],1)

    def test_bounded(self):
        d,_,_=history()
        d.stops=np.full(d.n,.06)
        candle(d,1,10700,10900,9700,10200)
        candle(d,1,10000,11520,8100,9000,1)
        candle(d,1,10000,10800,8100,9200,2)
        candle(d,2,8600,8800,8400,8500,2)
        d.tape[d.lut[5,3],0]=2
        candle(d,20,7000,7000,7000,7000,4)
        i=np.arange(10)
        fill,y,bad,defer=bounded(d,i)
        self.assertFalse(fill[0])
        self.assertGreater(y[1],14.)
        self.assertLess(y[2],-14.)
        self.assertTrue(bad[3])
        self.assertTrue(defer[4])
        self.assertLess(y[4],-50)
        expected=labels(d,original(d,[]),i)
        np.testing.assert_allclose(expected.gain*100,y)
        candle(d,21,8600,8900,8500,8800,4)
        self.assertEqual(bounded(d,i)[1][4],y[4])
        with self.assertRaises(ValueError):bounded(d,[950])

    def test_removal(self):
        v=remove(np.repeat([1.,-1.],[30,10]),np.repeat([1,2],[30,10]))
        self.assertAlmostEqual(v['effective'],1.6)
        self.assertAlmostEqual(v['equal'],0.)
        self.assertAlmostEqual(v['maxPct'],75.)
        self.assertAlmostEqual(v['worst'],-1.)
        self.assertAlmostEqual(v['best'],1.)
        self.assertEqual(effective([]),0)

    def test_same_days(self):
        days=np.arange(120)
        y=np.tile([-8.,2.],60)
        q=np.column_stack((y,y>0,y<=-8))
        b=np.zeros_like(q)
        v=paired(q,b,y,days,(0,119))
        self.assertAlmostEqual(v['mse'],34.)
        np.testing.assert_allclose(v['mseCI'],[34.,34.])
        self.assertEqual(v['abs'],5.)
