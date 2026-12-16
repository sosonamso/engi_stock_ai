import unittest
import numpy as np
from ...data import FEE
from ..ledger import simulate
from ..test_orders import candle,stub
from ..bplace import stop
from .execution import rise,plan,source,bid_limit
from .friction import partition


def trial():
    d=stub(52,3)
    d.stops=np.full(d.n,.06)
    d.x[:,44]=np.log1p(1.e10)
    top=[[0,1,2]]+[[] for _ in range(d.days-1)]
    return d,top


class Proof(unittest.TestCase):
    def setUp(self):self.db,self.top=trial()

    def model(self):return plan(self.db,self.top,'regular')

    def test_touch_reversal(self):
        candle(self.db,1,10000,10100,9000,9100)
        a=self.model()
        x=rise(a)
        self.assertFalse(a.base.fill[0])
        self.assertEqual(x.raw[0],10100)
        self.assertEqual(partition(a,source(a,x))[0],'reversal')
        r=simulate(self.db,[source(a,x)],(0,32),slots=1)
        self.assertEqual(r.trades[0].reason,'stop')
        self.assertEqual(r.trades[0].end,2)

    def test_gap_band(self):
        candle(self.db,1,10250,10700,9900,10300)
        candle(self.db,1,10300,10600,9800,9900,1)
        candle(self.db,1,10300,10600,10250,10400,2)
        a=self.model()
        np.testing.assert_equal(rise(a).raw,[10250,0,0])
        np.testing.assert_equal(rise(a,style='fade').raw,[10250,10250,0])
        self.assertFalse(rise(a,style='ioc').fill.any())
        self.assertFalse(rise(a,where='later').fill.any())

    def test_late_exit(self):
        candle(self.db,1,9930,12000,9600,10990)
        a=self.model()
        x=rise(a)
        sim=lambda mode: simulate(self.db,[source(a,x,'paid',mode)],(0,30),slots=1).trades[0]
        self.assertEqual(sim('none').reason,'target')
        self.assertEqual(sim('all').reason,'time')
        self.assertAlmostEqual(sim('all').cost,sim('all').qty*10120*(1+FEE))

    def test_proof(self):
        candle(self.db,1,10000,10110,9900,9920)
        candle(self.db,1,10140,10900,9900,9920,1)
        candle(self.db,1,10250,10900,9900,9920,2)
        a=self.model()
        x=rise(a,style='proof')
        np.testing.assert_equal(x.raw,a.base.raw)
        for s in (source(a,x,'mark','none'),source(a,a.base,'mark','none')):
            ref=stop(self.db,a.ix,cap=a.weights)
            run=lambda t:simulate(self.db,[t],(0,30))
            np.testing.assert_allclose(run(s).nav,run(ref).nav,rtol=0,atol=1.e-6)

    def test_rest(self):
        candle(self.db,1,9620,9950,9580,9760)
        candle(self.db,1,10100,10800,9900,9980,1)
        candle(self.db,1,10100,10800,9870,9980,2)
        a=self.model()
        x=bid_limit(a)
        np.testing.assert_equal(x.raw,[9630,0,9900])
        np.testing.assert_equal(x.late,[False,False,True])
        self.assertEqual(bid_limit(a,touch=True).raw[1],9900)
        self.assertEqual(bid_limit(a,0.,atr=.5).cap[2],9850)

    def test_budget(self):
        candle(self.db,1,9990,10010,9500,9710)
        a=self.model()
        first=source(a,rise(a))
        r=simulate(self.db,[first],(0,30),slots=1)
        self.assertEqual(r.offered,1)
        self.assertEqual(len(r.trades),0)
        self.assertGreater(r.committed[1],.09)
        candle(self.db,1,9990,12000,9500,9710)
        b=self.model()
        c=source(b,rise(b))
        self.assertEqual(c.queue,first.queue)
        np.testing.assert_equal(b.base.reserve,a.base.reserve)
        self.assertEqual(simulate(self.db,[c],(0,30),slots=1).committed[1],r.committed[1])

    def test_more_ticks(self):
        a=self.model()
        self.assertEqual(rise(a,slip=0.,steps=3).raw[0],10130)
        self.assertEqual(rise(a,chase=0.,steps=3).raw[0],10100)
        self.assertFalse(rise(a,chase=0.,style='proof').fill[0])
        for kw in ({'style':'none'},{'steps':-1},{'chase':-.1},{'where':'known'}):
            with self.assertRaises(ValueError):rise(a,**kw)

    def test_break(self):
        self.db.tape[self.db.lut[1,1],0]=2
        candle(self.db,1,10160,10160,10160,10160,2)
        a=self.model()
        np.testing.assert_equal(rise(a).fill,[True,False,False])
        np.testing.assert_equal(bid_limit(a,0).fill,[True,False,False])
