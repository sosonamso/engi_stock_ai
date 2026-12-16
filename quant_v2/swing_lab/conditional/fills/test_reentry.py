from dataclasses import replace
import unittest
import numpy as np
from ..test_orders import candle
from .test_execution import trial
from .execution import plan
from .hold_points import Monitor
from .hold_trials import Paths,tables
from .repeats import (priority,history,account,recent,observations,disjoint,
                      attribution,contrast)


class Repeated(unittest.TestCase):
    def setUp(self):
        d,top=trial()
        d.allowed=np.ones(d.days,bool)
        d.year=np.full(d.days,2024)
        d.breadth=np.full((d.days,2),.6)
        self.d=d
        self.m=Monitor(np.arange(len(d.tape))-1,np.ones(d.n),np.ones(d.n),np.full(d.days,3),
                       np.full(d.n,70),np.zeros(d.n,bool))
        self.top=[list(3*t+np.arange(3)) for t in range(d.days)]

    def prepare(self):
        s=tables(plan(self.d,self.top,'regular'))['B']
        self.p=Paths(self.d,s,self.m,0)
        self.distance,self.rank=history(self.d,s)
        return self.p

    def go(self,k,start=0):return account(self.p,None,(start,49),self.distance,k)

    def test_clock(self):
        candle(self.d,1,10000,10200,8900,9000)
        candle(self.d,2,9000,9400,8900,9100)
        candle(self.d,3,9100,9630,9050,9600)
        self.prepare()
        def path(k,start=0):return [(x.day,x.end) for x in self.go(k,start).trades if self.d.sid[x.ix]==0]
        self.assertEqual(path('standard')[:2],[(1,2),(3,22)])
        self.assertEqual(path('stop1')[:2],[(1,2),(4,23)])
        self.assertEqual(path('stop5')[:3],[(1,2),(8,27),(28,47)])
        self.assertEqual(path('all5')[:3],[(1,2),(8,27),(33,49)])
        self.assertEqual(path('stop5',2),path('standard',2))
        r=self.go('standard')
        q=self.go('stop5')
        self.assertEqual(q.blocked,5)
        self.assertEqual(len(recent(self.d,r)['stop']),1)
        self.assertEqual(len(recent(self.d,q)['stop']),0)
        a=attribution(self.d,r,q)
        self.assertEqual(a['dropped'],a['added'])
        self.assertAlmostEqual(a['delta'],(q.nav[-1]-r.nav[-1])/1.e6)

    def test_target_not_stop(self):
        candle(self.d,2,10000,11600,9900,10200)
        self.prepare()
        s=[x.day for x in self.go('stop5').trades if self.d.sid[x.ix]==0]
        t=[x.day for x in self.go('target5').trades if self.d.sid[x.ix]==0]
        self.assertEqual((s[:2],t[:2]),([1,3],[1,8]))
        self.assertEqual(self.go('stop5').blocked,0)

    def test_empty_buy(self):
        candle(self.d,1,10600,11000,9900,10300)
        self.prepare()
        r=self.go('all5')
        self.assertEqual(min(x.day for x in r.trades if self.d.sid[x.ix]==0),2)
        self.assertFalse(any(x.ix==0 for x in r.trades))

    def test_reordering(self):
        for t in range(1,6):self.top[t]=[3*t]
        p=self.prepare()
        d=self.distance
        self.assertEqual(d[p.s.queue[6][1]],6)
        self.assertEqual(priority(p.s,d,'freshFirst').queue[6],[9,10,8])
        self.assertEqual(priority(p.s,d,'onlyRepeat').queue[6],[8])
        self.assertEqual(priority(p.s,d,'yesterday').queue[1],[3])
        self.assertEqual(priority(p.s,d,'onlyFresh').queue[0],[0,1,2])
        self.assertEqual(p.s.queue[6],[8,9,10])
        o=observations(p,d,self.rank)
        self.assertEqual(contrast(o,(0,40),o['t']<=10,True)['pairs'],1)

    def test_independent(self):
        p=self.prepare()
        z=disjoint(p.maturity((0,51)))
        self.assertEqual([x.origin for x in z],[0]*3+[20]*3)

    def test_review_independent(self):
        self.m.points[3:]=10
        self.prepare()
        a=self.go('drop')
        b=self.go('review5')
        self.assertEqual(len(recent(self.d,a)['review']),3)
        self.assertEqual(b.blocked,15)
        self.assertEqual(self.go('stop5').blocked,0)

    def test_band_and_day(self):
        t=np.repeat(np.arange(65),4)
        o=dict(t=t,rank=np.tile([1,2,4,5],65),days=np.tile([7,2,1,8],65),
               net=np.tile([1,0,2,5],65),filled=np.ones(len(t),bool))
        z=contrast(o,(0,64),t<65,True)
        self.assertEqual(z['dates'],65)
        self.assertEqual(z['pairs'],130)
        self.assertEqual(z['delta'],2.)
        np.testing.assert_allclose(z['ci60'],2.)
