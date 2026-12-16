import unittest
from types import SimpleNamespace
import numpy as np
from ..test_orders import candle
from ..ledger import simulate,original
from .test_score_tape import history
from .score_tape import events
from .score_admit import ranked,queued,pair_candidates,combine
from .scorecash import contributions


class AdmitTest(unittest.TestCase):
    def setUp(self):
        d,self.mon,points=history()
        d.x[:,44]=np.log1p(1.e10)
        self.z=SimpleNamespace(db=d,i=np.arange(d.n),t=d.t,order=np.arange(d.n),
                       orig=np.zeros(d.n,bool),high=np.zeros(d.n,bool),mask={})
        self.z.orig[80]=True
        self.z.high[80:84]=True
        self.z.high[90:94]=True
        self.z.high[100:104]=True
        self.z.orig[92:94]=True
        self.d=d

    def test_order_and_overlap(self):
        src,alt,primary=queued(self.z,'high','regular')
        np.testing.assert_array_equal(src.ids[src.queue[8]],[80,83,82,81])
        self.assertFalse(alt&primary)
        self.assertEqual(len(alt),9)
        self.assertEqual(len(primary),3)
        np.testing.assert_array_equal(ranked(np.array([3,6,6,0]),np.array([0,0,0,1],bool)),[3,1,2,0])

    def test_slots_and_displacement(self):
        src,alt,primary=queued(self.z,'high','regular')
        journal=[]
        v=simulate(self.d,[src],(0,20),journal=journal)
        # 80 and 83 are still held. 93 and 90 cannot overwrite them.
        self.assertEqual([j[1] for j in journal],[80,83,92,91])
        data=contributions(v,journal,alt,primary,self.d)
        self.assertEqual(data['R2']['n'],2)
        self.assertEqual(data['new']['n'],2)
        self.assertNotIn('profit',data['new'])

    def test_misses_use_slots(self):
        for i in (0,3):candle(self.d,9,10700,11000,10200,10500,i)
        src,_,_=queued(self.z,'high','regular')
        picks=[]
        v=simulate(self.d,[src],(0,9),journal=picks)
        self.assertEqual(v.offered,2)
        self.assertEqual(len(v.trades),0)
        self.assertEqual([j[1] for j in picks],[80,83])

    def test_blend_aligned(self):
        src,_,_=queued(self.z,'breakout','hard')
        self.assertEqual(src.y.start.price[0],0)
        self.assertEqual(src.y.start.price[1],10100)
        self.assertAlmostEqual(src.y.start.raw[0],10020.)
        self.assertGreater(src.y.start.raw[1],10100)
        orig,_,_=queued(self.z,'one','regular')
        self.assertGreater(orig.y.end[0],orig.y.end[1])
        self.assertEqual(orig.y.end[1],9)
        single,_,_=queued(self.z,'base','regular')
        with self.assertRaises(ValueError):combine(src.y,single.y,np.full(3,True))

    def test_extra_weight(self):
        src,alt,_=queued(self.z,'small','regular')
        for k,i in enumerate(src.ids):
            self.assertEqual(src.cap[k],.05 if i in alt else .10)

    def test_non_high_peer(self):
        self.mon.points[77:81]=92
        a=events(self.d,self.mon)
        keep,lost=pair_candidates(a,self.z.order)
        self.assertEqual(lost,0)
        self.assertEqual(keep.sum(),4)
        self.assertFalse((a.sets['high']&keep).any())
        self.assertEqual(set(a.t[keep]),{7,8})

    def test_extra_never_on(self):
        self.d.allowed[8]=True
        with self.assertRaises(AssertionError):queued(self.z,'high','regular')

    def test_breakout_quota_after_else(self):
        self.d.allowed[7]=True
        self.d.stops=np.full(self.d.n,.06)
        rows=[[] for _ in self.d.dates]
        rows[7]=[74,75,76]
        b=original(self.d,rows)
        extra,_,_=queued(self.z,'breakout','regular')
        j=[]
        simulate(self.d,[b,extra],(0,9),journal=j)
        self.assertEqual([t[0] for t in j],['B']*3+['extra']*2)
