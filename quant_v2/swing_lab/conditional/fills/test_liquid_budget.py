import unittest
from types import SimpleNamespace
import numpy as np
from ..ledger import original
from ..test_orders import candle
from .test_score_tape import history
from .liquid_scores import offer
from .liquid_budget import Limit,MENU,eligible,prepare_book,run,verify


class OverlayBudget(unittest.TestCase):
    def setUp(self):
        d,m,p=history()
        d.x[:,44]=np.log1p(3.e10)
        d.stops=np.full(d.n,.08)
        d.allowed[5]=True
        early=[[] for t in d.dates]
        early[5]=[56,57]
        i=np.arange(d.n)
        high=(d.t>=15)&(d.t<=17)
        main=(i==150)
        self.z=SimpleNamespace(db=d,t=d.t,i=i,orig=main,liquid=high,order=i,orders={},
          mask={'base':np.zeros(d.n,bool),'liquid':high},high=high)
        self.b=original(d,early)
        self.d=d

    def prepare(self):
        return prepare_book(self.z,self.b,offer(self.z),(0,30))

    def test_dynamic_caps(self):
        self.assertAlmostEqual(eligible(MENU['atr'],1.e8,.1,0.,0,0),5.e6)
        self.assertAlmostEqual(eligible(MENU['gross10'],1.e8,.1,8.e6,1,1),2.e6)
        self.assertAlmostEqual(eligible(MENU['gross10'],1.e8,.1,11.e6,1,1),0.)
        self.assertEqual(eligible(MENU['oneLot'],1.e8,.1,0.,1,0),0.)
        self.assertEqual(eligible(MENU['oneOrder'],1.e8,.1,0.,0,1),0.)

    def test_reference(self):
        s=self.prepare()
        for key in ('base','full','middle','half'):
            r=run(s,MENU[key])
            self.assertLess(verify(s,r,'regular',key,'liquid'),.01)

    def test_budget_counts(self):
        s=self.prepare()
        v=run(s,MENU['full']).stats
        self.assertEqual(v['b'],2)
        self.assertEqual(v['r'],1)
        self.assertEqual(v['extra'],5)
        self.assertEqual(run(s,MENU['oneOrder']).stats['extra'],3)
        self.assertEqual(run(s,MENU['twoLots']).stats['extra'],2)
        self.assertLessEqual(run(s,MENU['pair']).stats['reserve'],10.0001)

    def test_immediate_miss(self):
        candle(self.d,16,11400,11800,10000,10300,9)
        v=run(self.prepare(),MENU['full'])
        self.assertEqual(v.stats['extra'],4)
        self.assertEqual(v.stats['submitted'],5)
        self.assertEqual(v.orders[3][0],159)
        self.assertEqual(v.orders[4][0],169)

    def test_low_vs_exit_open(self):
        candle(self.d,16,10000,10500,9000,10400,9)
        candle(self.d,17,10800,11000,5500,7000,9)
        v=run(self.prepare(),MENU['oneLot'])
        self.assertLess(v.stats['atLow'],v.stats['dd'])
        self.assertGreater(v.stats['atLow'],-3.)
        self.assertLess(v.stats['shock30'],v.stats['dd'])

    def test_missing_does_not_lower_nav(self):
        r=run(self.prepare(),Limit(0.))
        self.assertEqual(r.stats['extra'],0)
        self.assertAlmostEqual(r.stats['shock30'],r.stats['dd'])
        self.assertAlmostEqual(r.stats['atLow'],r.stats['dd'])
