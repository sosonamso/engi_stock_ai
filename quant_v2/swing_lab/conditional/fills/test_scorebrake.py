import unittest
from types import SimpleNamespace
import numpy as np
from ..test_orders import candle
from ..ledger import original
from .test_score_tape import history
from .liquid_scores import offer
from .liquid_budget import prepare_book,run,MENU
from .scorebrake import stop_candidates,direct,restrict,safety


class BrakeTest(unittest.TestCase):
    def setUp(self):
        d,m,p=history()
        d.x[:,44]=np.log1p(3.e10)
        d.stops=np.full(d.n,.08)
        d.breadth=np.full((d.days,2),.20)
        self.d=d
        self.p=np.arange(d.n)
        self.z=SimpleNamespace(db=d,t=d.t,i=self.p,orig=self.p==150,
            liquid=(d.t==15),orders={},mask={},order=self.p)
        self.b=original(d,[[] for _ in d.dates])

    def test_intraday_recovery(self):
        candle(self.d,16,10000,10600,9200,10500,9)
        candle(self.d,17,10600,11000,10000,10700,9)
        q=offer(self.z)
        v=stop_candidates(self.z,q,'intraday4','regular')
        w=stop_candidates(self.z,q,'close4','regular')
        self.assertLess(v.src.y.net[-1],-.04)
        self.assertGreater(w.src.y.net[-1],.05)
        self.assertEqual(w.src.y.net[-1],q.src.y.net[-1])

    def test_gap_no_sale_at_stop(self):
        candle(self.d,16,10000,10150,9100,9500,9)
        candle(self.d,17,8800,9650,8700,9400,9)
        q=offer(self.z)
        w=stop_candidates(self.z,q,'close4','regular')
        self.assertLess(w.src.y.net[-1],-.12)
        self.assertEqual(w.src.y.end[-1],17)
        v=run(prepare_book(self.z,self.b,q,(0,30)),MENU['four'])
        check=direct(v,q,w,(0,30))
        self.assertEqual(check['mature'],1)
        self.assertEqual(check['earlier'],1)

    def test_original_first(self):
        s=prepare_book(self.z,self.b,offer(self.z),(0,30))
        v=run(restrict(s,np.zeros(self.d.n,bool)),MENU['four'])
        self.assertEqual(v.stats['extra'],0)
        self.assertEqual(v.stats['r'],1)

    def test_previous_only(self):
        d=self.d
        f=SimpleNamespace(good=np.ones(d.n,bool),atrMove=np.zeros(d.n))
        before=safety(d,f)
        d.x[d.t>=20,0]=-.1
        d.breadth[20:,0]=.1
        after=safety(d,f)
        self.assertTrue(before['mild'][10])
        self.assertFalse(after['mild'][20])
        self.assertFalse(after['med3'][20])
        for key in before:np.testing.assert_equal(before[key][:20],after[key][:20])
