import unittest
from types import SimpleNamespace
import numpy as np
from . import test_contest
from .scorecombo import budget,verify,contrasts,ROUTES,CHOICES
from .contest_books import prepared,modes
from .execution import plan
from .liquid_budget import MENU,run
from .liquid_scores import offer


class CombinedRisk(unittest.TestCase):
    def setUp(self):
        d,top,_=test_contest.Comparison().panel(True)
        i=np.arange(d.n)
        main=i==60
        high=d.t==20
        self.z=SimpleNamespace(db=d,i=i,t=d.t,orig=main,liquid=high,order=i,orders={},
            mask={'base':np.zeros(d.n,bool),'liquid':high})
        self.full=offer(self.z,'liquid')
        self.base=offer(self.z,'base')
        self.src=modes(plan(d,top,'regular'))

    def calc(self,key,span,vol,choice):
        a=prepared(self.z.db,self.src,self.full.src,key,span)
        b=budget(self.z,self.src,self.full,key,span,a,vol)
        r=run(b,MENU[choice])
        if choice in ('base','full'):
            arm=self.base if choice=='base' else self.full
            self.assertLess(verify(self.z,self.src,arm,key,span,vol,r),.01)
        return r

    def test_pauses_and_auction(self):
        for k in ROUTES:
            for cap in ('default','auction','equal'):
                for p in ('base','full'):
                    for span in ((0,45),(6,61)):
                        self.calc(k,span,cap,p)

    def test_timeout_never_delays_recovery(self):
        r=self.calc('zoneWait',(0,45),'default','pair')
        self.assertEqual(r.stats['extra'],1)
        self.assertEqual(r.stats['r'],1)
        self.assertLessEqual(r.stats['reserve'],5.)
        self.assertIn(62,[i for i,_ in r.orders])
        self.assertFalse(any(i in range(63,75) for i,_ in r.orders))

    def test_contrasts_include_paired_controls(self):
        keys=[a+'.'+b for a in ROUTES for b in CHOICES]
        pairs=contrasts(keys)
        self.assertIn(('liquidOpen.pair','liquidOpen.base'),pairs)
        self.assertIn(('zoneWait.four','standard.four'),pairs)
        self.assertEqual(len(set(tuple(sorted(p)) for p in pairs)),len(pairs))
