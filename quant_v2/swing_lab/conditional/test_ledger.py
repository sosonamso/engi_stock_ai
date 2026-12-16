import unittest
import numpy as np
from .test_orders import stub,candle
from .orders import execute,Bid
from .outcome import play,Exit
from .ledger import feed,simulate,original,metrics
from ..rebuild.book import replay,Strategy,TESTS


class CashTest(unittest.TestCase):
    def setUp(self):
        self.db=d=stub(80,3)
        d.x[:,44]=np.log1p(5e9)
        d.stops=np.full(len(d.x),.07)
    def test_equal(self):
        d=self.db
        candle(d,10,12000,12500,9800,12000)
        candle(d,11,9500,10000,9100,9500,2)
        a=np.arange(len(d.t)).reshape(-1,3).tolist()
        x=simulate(d,[original(d,a)],(1,57))
        y=replay(d,Strategy(a),(1,57),TESTS['strict'])
        np.testing.assert_allclose(x.nav,y.nav,rtol=0,atol=.001)
        np.testing.assert_allclose(x.exposure,y.exposure)
        self.assertEqual(x.offered,y.offered)
    def test_no_refill(self):
        d=self.db
        y=play(d,execute(d,[0,1,4,7,10,13,16],Bid('plus3',wait=5)))
        x=simulate(d,[feed(d,y)],(0,10),slots=1)
        self.assertEqual(x.offered,2)
        self.assertEqual(len(x.trades),0)
        self.assertGreater(x.checks['reservation'],8.)
        self.assertAlmostEqual(x.nav[-1],1e8)
    def test_gap(self):
        d=self.db
        candle(d,1,10800,11100,9990,10500)
        y=play(d,execute(d,[0,1,4],Bid('plus1',wait=5)))
        r=simulate(d,[feed(d,y)],(0,6),slots=1)
        self.assertEqual(y.start.closed[0],1)
        self.assertEqual(r.offered,2)
        self.assertEqual(len(r.trades),1)
        self.assertEqual(r.trades[0].day,2)
        self.assertEqual(r.trades[0].ix,4)
    def test_prefix(self):
        d=self.db
        candle(d,5,10100,11900,10000,11550)
        x=execute(d,[0],Bid('plus1'))
        y=play(d,x)
        r=simulate(d,[feed(d,y)],(0,4))
        self.assertTrue(y.hit[0])
        self.assertLess(r.trades[0].pnl,0)
        self.assertEqual(r.trades[0].reason,'end')
        self.assertAlmostEqual(simulate(d,[feed(d,y)],(0,5)).trades[0].pnl,y.net[0])
    def test_funding(self):
        d=self.db
        e=Exit(hold=1,risk=1.,gain=10.,flat=.004,tick=False)
        x=execute(d,np.arange(len(d.t)),Bid('open',slip=0.))
        y=play(d,x,e)
        r=simulate(d,[feed(d,y,flat=.004,cap=1.)],(0,40),slots=2,capital=1e6)
        self.assertEqual(len(r.trades),80)
        self.assertEqual(r.checks['maxSlots'],2)
        self.assertAlmostEqual(sum(q.cost for q in r.trades)*.004,1e6-r.nav[-1])
        self.assertGreaterEqual(r.checks['minCash'],0)
        self.assertEqual(metrics(d,r)['win'],0)
    def test_seats(self):
        d=self.db
        y=play(d,execute(d,np.arange(len(d.t)),Bid('open')))
        r=simulate(d,[feed(d,y,seats=1),feed(d,y,tag='other',seats=1)],(0,25))
        self.assertEqual(r.checks['maxSlots'],2)
        self.assertEqual(r.checks['counts'],{'signal':2,'other':2})
    def test_classic(self):
        d=self.db
        candle(d,1,9900,10000,8800,8800)
        candle(d,2,9000,10000,8900,9800)
        y=play(d,execute(d,[0],Bid('open')))
        r=simulate(d,[feed(d,y,classic=TESTS['strict'])],(0,23))
        self.assertEqual(r.trades[0].end,2)
        self.assertEqual(r.trades[0].reason,'stop')
        self.assertLess(r.trades[0].pnl,-.09)

    def test_routing(self):
        from .combination import split
        d=self.db
        x=np.arange(len(d.t)).reshape(-1,3).tolist()
        y=play(d,execute(d,np.arange(len(d.t)),Bid('plus1')))
        raised=feed(d,y,tag='B',classic=TESTS['strict'])
        base=original(d,x)
        for k,ref in ((False,base),(True,raised)):
            table=split(base,raised,np.full(d.days,k,bool))
            a=simulate(d,table,(0,d.days-1))
            b=simulate(d,[ref],(0,d.days-1))
            np.testing.assert_allclose(a.nav,b.nav)

    def test_attribution(self):
        from .test_features import sample
        from .opportunity import labels,paired,flatix,stop
        d=sample(340,3)
        d.stops=np.full(d.n,.07)
        grid=np.arange(d.n).reshape(-1,3)
        ix=flatix(grid)
        y=labels(d,original(d,grid),ix)
        z=labels(d,stop(d,ix),ix)
        result=paired(d,y,z,(1,339),np.ones(d.n,bool))
        self.assertGreater(result['skipped'],0)
        self.assertGreater(result['both'],0)
        self.assertAlmostEqual(result['costBoth']+result['saved']+result['extra'],result['delta'])
