from dataclasses import replace
import unittest
import numpy as np
from ..ledger import simulate
from ..test_orders import candle,stub
from .execution import plan
from .test_execution import trial
from .hold_trials import tables
from .recovery_zone import state,onset,screen,select,shuffle,sample
from .breadthreset import route,capacity


class BreadthHistory(unittest.TestCase):
    def test_ends(self):
        d=stub(100,1)
        d.breadth=np.full((d.days,2),.65)
        d.breadth[[1,2,22,43,45,80]]=[.50,.35]
        d.breadth[4]=[.50,.35001]
        d.ptr=np.arange(101)*100
        d.ptr[-1]-=1
        d.breadth[-1]=[.55,.3]
        z=state(d)
        self.assertEqual(list(np.flatnonzero(z)),[1,2,22,43,45,80])
        self.assertEqual(list(np.flatnonzero(onset(z))),[1,43,80])
        m=np.zeros((100,4))
        m[:]=[10,80,100,90]
        m[1,0]=-10
        c=sample(m,z,(0,99))
        self.assertEqual((c['days'],c['episodes'],c['good']),(5,2,2))
        self.assertAlmostEqual(c['first'],0.)

    def test_clock(self):
        d,top=trial()
        for t in [24,26]:top[t]=list(t*3+np.arange(3))
        for j in range(3):candle(d,25,10000,10050,9900,10000,j)
        a=plan(d,top,'regular')
        b=tables(a)
        d.allowed=np.ones(d.days,bool)
        zone=np.zeros(d.days,bool)
        zone[0]=True
        mixed=route(d,b,zone)
        r=simulate(d,[mixed],(0,47))
        self.assertEqual([q.day for q in r.trades],[1]*3+[27]*3)
        self.assertAlmostEqual(r.trades[0].cost/r.trades[0].qty,10010*1.00015)
        self.assertAlmostEqual(r.trades[-1].cost/r.trades[-1].qty,10120*1.00015)
        for mode in ('touch','B'):
            x=simulate(d,[route(d,b,np.full(d.days,mode=='B'))],(0,47))
            y=simulate(d,[b[mode]],(0,47))
            np.testing.assert_allclose(x.nav,y.nav)
        events=capacity(d,r,np.isin(np.arange(d.days),[0,2,20,26]))
        self.assertEqual(events['used'],.75)
        self.assertEqual(events['deals'],6)
        self.assertEqual(events['rsiDays'],0)

    def test_draws(self):
        d=stub(40,40)
        f=np.arange(40)
        pool={0:(f[10:],f[:30],[f[10:13]]*10)}
        for k in ('blind','peer','top'):
            row,alt=shuffle(d,pool,k,np.random.default_rng(730))
            self.assertEqual(len(set(row[0])),10)
            if k=='peer':self.assertEqual(alt,7)
            if k=='top':self.assertLess(max(row[0]),30)
            else:self.assertGreaterEqual(min(row[0]),10)

    def test_caps(self):
        d=stub(40,40)
        d.x[:10,32]=np.arange(10)
        rows=[list(range(10))]+[[] for _ in range(39)]
        from ...rebuild.book import TESTS
        q=screen(d,rows,TESTS['strict'],scale=.5)
        self.assertEqual(q.cap(9),.025)
        self.assertEqual(q.cap(7),.05)
