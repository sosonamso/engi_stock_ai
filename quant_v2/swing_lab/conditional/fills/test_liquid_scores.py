import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from score_audit import Freshness
from ..test_orders import candle
from ..orders import execute,Bid
from ..breadth import NORMAL
from ..outcome import RECOVER,TIME,STOP,BREAK
from ..ledger import original
from .test_score_tape import history
from .liquid_scores import offer,exit_at_mean,terminal,verify
from .liquid_credit import summary,interval,compare,timing
from .scoreguard import book,cluster_id,cut_orders


class LiquidTest(unittest.TestCase):
    def setUp(self):
        d,self.mon,p=history()
        d.x[:,44]=np.log1p(9.e9)
        q=np.zeros(d.n,bool)
        q[130]=True
        grow=np.zeros(d.n,bool)
        grow[130:134]=True
        self.z=SimpleNamespace(db=d,i=np.arange(d.n),t=d.t,orig=q,order=np.arange(d.n),
            orders={},liquid=grow,mask={'base':np.zeros(d.n,bool),'liquid':grow},
            high=grow)
        self.b=original(d,[[] for t in d.dates])
        self.d=d

    def test_calendar(self):
        q=Freshness()
        with self.assertRaises(ValueError):q.first(0)
        q.advance()
        self.assertTrue(q.first(0))
        for _ in range(20):q.advance()
        self.assertFalse(q.first(0))
        for _ in range(21):q.advance()
        self.assertTrue(q.first(0))
        self.assertTrue(q.first(2))

    def test_core(self):
        v=offer(self.z)
        with patch('swing_lab.conditional.fills.liquid_scores.emit'):
            verify(self.z,v,'regular')
        r=book(self.z,self.b,v,(0,32))
        self.assertEqual([q[1] for q in r.journal],[130,133])
        self.assertEqual(r.offered,2)

    def test_delayed(self):
        v=offer(self.z,'lag')
        self.assertEqual(v.src.y.start.wait,2)
        self.assertEqual(set(v.src.y.start.day),{14,15})
        r=book(self.z,self.b,v,(0,14))
        self.assertEqual(r.offered,1)
        r=book(self.z,self.b,v,(0,15))
        self.assertEqual([t.day for t in r.trades],[14,15])
        candle(self.d,15,10700,11000,9900,10000,3)
        v=offer(self.z,'lag')
        r=book(self.z,self.b,v,(0,15))
        self.assertEqual([t.day for t in r.trades],[14])
        self.assertEqual(r.offered,2)

    def test_confirmation_open(self):
        candle(self.d,14,10000,10200,9900,10100,3)
        candle(self.d,15,10700,10800,9800,9950,3)
        candle(self.d,16,9900,10500,9200,10100,3)
        x=execute(self.d,[133],Bid('open'))
        y=exit_at_mean(self.d,x,NORMAL)
        w=exit_at_mean(self.d,x,NORMAL,lag=2)
        self.assertEqual(y.end[0],15)
        self.assertEqual(w.end[0],16)
        self.assertEqual(y.reason[0],RECOVER)
        self.assertGreater(y.net[0],0)
        self.assertLess(w.net[0],0)
        r=book(self.z,self.b,offer(self.z),(0,29))
        a=timing(self.d,[j for j in r.trades if j.ix==133]*10)
        self.assertAlmostEqual(a['lastGap'],6.)
        self.assertAlmostEqual(a['atClose'],1.)
        self.assertEqual(a['first'],10)

    def test_zero_fees_unavailable(self):
        w=offer(self.z,'oneSeat')
        self.assertEqual(len(w.src.queue[13]),2)
        self.assertTrue(w.extra[w.src.queue[13][1]])
        self.assertEqual(len(terminal(w,22,True).queue[13]),0)
        self.assertEqual(len(terminal(w,23,True).queue[13]),2)

    def test_locks(self):
        candle(self.d,15,6900,6900,6900,6900)
        self.d.tape[self.d.lut[15,1],0]=2
        x=execute(self.d,[130,131,132],Bid('open'))
        y=exit_at_mean(self.d,x,NORMAL)
        np.testing.assert_equal(y.reason,[STOP,BREAK,TIME])
        np.testing.assert_equal(y.end,[16,15,23])

    def test_clock_after_already_above(self):
        candle(self.d,13,9900,10800,9900,10200)
        candle(self.d,14,10300,10800,9900,10400)
        x=execute(self.d,[130],Bid('open'))
        r=exit_at_mean(self.d,x,NORMAL)
        w=exit_at_mean(self.d,x,NORMAL,cross=True)
        self.assertEqual(r.reason[0],RECOVER)
        self.assertEqual(w.reason[0],TIME)

    def test_block_dependency(self):
        t=np.array([2,5,5,20,39,40,41,65])
        mask=np.array([1,1,1,0,1,0,1,1],bool)
        np.testing.assert_equal(cluster_id(mask,t),[0,0,0,-1,1,-1,1,2])
        y=np.tile([-1,1,2],40)
        g=interval(np.arange(120),y,(0,119),60)
        np.testing.assert_allclose(g['ratio'],[1.5,1.5])
        self.assertAlmostEqual(summary(y)['breakeven'],40.)

    def test_no_new_orders(self):
        v=offer(self.z)
        q=SimpleNamespace(**vars(v))
        q.src=cut_orders(self.z,v,np.zeros(self.d.n,bool))
        r=book(self.z,self.b,q,(0,29))
        self.assertEqual(r.offered,1)
        self.assertEqual(r.trades[0].ix,130)
        self.assertEqual(compare(r,r,v.alt,v.primary),{'n':0})
