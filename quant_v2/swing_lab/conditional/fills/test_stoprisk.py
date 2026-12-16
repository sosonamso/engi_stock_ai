import unittest
import numpy as np
from ..test_orders import candle
from .test_execution import trial
from .execution import plan
from .hold_trials import tables
from .stop_path import policy,review,decompose,Replay,losses,comparison
from ..ledger import simulate
from ...data import SEG


class Control(unittest.TestCase):
    def setUp(self):
        self.db,self.top=trial()
        self.db.allowed=np.ones(self.db.days,bool)

    def s(self,entry='B'):
        return tables(plan(self.db,self.top,'regular'))[entry]

    def path(self,mode='standard',entry='B',j=0,end=28):
        return review(self.db,policy(self.db,self.s(entry),mode),j,end)

    def test_partial(self):
        candle(self.db,1,10000,10050,9200,9350)
        candle(self.db,2,9100,10150,9000,10100)
        a,b=self.path()
        self.assertEqual(b.reason,'stop')
        self.assertEqual(a.alert,(1,.935))
        q=decompose(self.db,a,b)
        np.testing.assert_allclose(q[:3],[6.,.5,2.5])
        self.assertGreater(q[3],.15)
        self.assertAlmostEqual(sum(q[:4]),q[4])
        for key in ('two','shallow','none'):
            u,v=self.path(key)
            self.assertIsNone(u.alert)
            self.assertEqual((v.end,v.reason),(20,'time'))

    def test_fresh_confirm(self):
        for t in [2,4,5]:candle(self.db,t,9700,10300,9200,9300)
        self.assertEqual(self.path('two')[1].end,6)
        self.assertEqual(self.path('shallow')[1].end,6)
        candle(self.db,4,9900,9950,9200,9270)
        self.assertEqual(self.path('shallow')[1].end,5)
        self.assertEqual(self.path('two')[1].end,6)

    def test_delayed(self):
        candle(self.db,1,10000,10050,9200,9350)
        candle(self.db,2,6600,6600,6600,6600)
        candle(self.db,3,7000,8200,6800,7250)
        a,b=self.path()
        self.assertEqual((b.end,b.reason),(3,'stop'))
        self.assertEqual(decompose(self.db,a,b)[6],2)
        self.assertEqual(self.path('guard')[1].reason,'stop')
        self.db.tape[self.db.lut[2,0],SEG]=2
        u,v=self.path()
        self.assertEqual(v.reason,'break')
        self.assertIsNotNone(u.alert)
        with self.assertRaises(AssertionError):decompose(self.db,u,v)

    def test_backup(self):
        candle(self.db,1,10000,10200,8400,10000)
        candle(self.db,2,8700,10000,8100,9700)
        v,z=self.path('guard')
        self.assertTrue(v.gap)
        self.assertEqual((z.end,z.reason),(2,'guard'))
        self.assertLess(z.pnl,-.13)
        self.assertGreater(z.pnl,-.14)
        self.assertLess(self.path('stressLow')[1].pnl,-.19)
        candle(self.db,2,10000,10200,9200,9800)
        self.assertEqual(self.path('guard')[1].reason,'time')
        self.assertEqual(self.path('same')[1].reason,'guard')
        self.assertEqual(self.path('guard','touch')[1].reason,'guard')

    def test_path(self):
        candle(self.db,2,10000,11600,9000,9800)
        self.assertTrue(self.path('guard')[0].both)
        self.assertTrue(self.path('targetFirst')[0].both)
        self.assertEqual(self.path('targetFirst')[1].reason,'target')
        self.assertEqual(self.path('guard')[1].reason,'guard')
        candle(self.db,2,11900,12100,8800,9300)
        self.assertFalse(self.path('guard')[0].both)
        self.assertEqual(self.path('guard')[1].reason,'target')

    def test_size(self):
        s=self.s()
        self.db.stops[:]=.12
        np.testing.assert_allclose(policy(self.db,s,'buffer').cap,.005/.15)
        np.testing.assert_allclose(policy(self.db,s,'risk').cap,.005/.12)
        self.assertTrue((policy(self.db,s,'small').cap==.75*s.cap).all())
        with self.assertRaises(ValueError):policy(self.db,s,'random')

    def test_mark(self):
        candle(self.db,2,9900,9950,8900,9900)
        s=self.s()
        p=Replay(self.db,s)
        q=lambda mode:simulate(self.db,[p.src[mode]],(0,4))
        a,b=q('standard'),q('guard')
        z=p.attribution(a,b,'guard')
        self.assertEqual(z['delta'],z['oldDirect'])
        self.assertLess(z['delta'],0)
        self.assertEqual(losses(self.db,a)['count'],len(a.trades))
