from dataclasses import replace
import unittest
import numpy as np
from ..test_orders import stub,candle
from .execution import plan
from .hold_points import Monitor
from .hold_trials import Paths,tables,selected
from .holdai import rules
from .hold_learning import make,split,signals,ridge,Sample,features


class Response(unittest.TestCase):
    def setUp(self):
        d=stub(85,5)
        d.year=np.full(d.days,2024)
        d.breadth=np.full((d.days,2),.65)
        d.allowed=np.ones(d.days,bool)
        d.stops=np.full(d.n,.06)
        d.x[:,44]=np.log1p(1.e10)
        d.ptr=5*np.arange(d.days+1)
        d.z=np.zeros((d.n,50))
        d.base=np.zeros(d.n)
        self.db=d
        self.top=[[] for _ in range(d.days)]
        self.top[22]=[110,111,112,113,114]
        self.top[-6]=[5*(d.days-6)+j for j in range(5)]
        self.mon=Monitor(np.arange(len(d.tape))-1,np.ones(d.n),np.ones(d.n),np.full(d.days,3),
                         np.full(d.n,70),np.zeros(d.n,bool))

    def sample(self,name='B'):
        a=plan(self.db,self.top,'regular')
        p=Paths(self.db,tables(a)[name],self.mon,0,fn=rules)
        return p,make(p,name)

    def test_only_after_close(self):
        p,t=self.sample()
        candle(self.db,26,8520,12100,8510,11200)
        self.db.z[130:]=4.
        self.db.breadth[26:]=.95
        self.mon.points[130:]=99
        u,q=self.sample()
        self.assertEqual(t.decision[0],25)
        self.assertEqual(t.ready[0],42)
        self.assertGreater(q.y[0],.29)
        self.assertNotEqual(t.y[0],q.y[0])
        for k in q.x:np.testing.assert_array_equal(t.x[k][0],q.x[k][0])
        np.testing.assert_array_equal(t.path[0],q.path[0])
        self.assertTrue(np.isnan(t.y[-5:]).all())

    def test_skip_sold_and_pending(self):
        candle(self.db,25,10100,11600,10000,10100)
        candle(self.db,25,10100,10200,9000,9100,1)
        p,q=self.sample()
        self.assertNotIn(110,q.indices)
        self.assertNotIn(111,q.indices)
        self.assertEqual(len(q.y),8)

    def test_released_position(self):
        p,q=self.sample()
        a=np.arange(len(q.y))/100-.04
        v={k:a for k in ('mlp','cnn','lstm','gru','blend')}
        count,full=signals(p,q,(v,{'blend':a+.5},{}))
        self.assertEqual((count,full),(len(a),len(a)))
        self.assertTrue(np.all(np.flatnonzero(p.selector['ai_blend'].sum(0))==2))
        records=selected(p,p.maturity((0,80)),'ai_blend',80)
        self.assertEqual(len(records),4)
        self.assertTrue(all(z[-1].end==26 for z in records))

    def test_purge(self):
        pts=np.arange(75)
        x=Sample(pts,pts,pts,pts+3,pts+20,np.where(pts<60,0.,np.nan),{},None)
        train,test=split(x,52,75)
        self.assertEqual((min(train),max(train)),(0,31))
        self.assertEqual((min(test),max(test)),(49,72))
        late=x.ready.copy();late[1]=52
        tr,q=split(replace(x,ready=late),52,75)
        self.assertNotIn(1,tr)
        np.testing.assert_array_equal(q,test)

    def test_edge(self):
        self.mon.index[self.db.lut[25,0]]=-1
        self.db.x[110,32]=0
        _,q=self.sample('touch')
        self.assertTrue(np.isfinite(q.x['scored']).all())
        self.assertEqual(q.x['scored'][0,-7],1.)
        self.assertEqual(q.path.shape,(10,20,8))
        x=np.zeros((5,4))
        a=ridge(x,np.array([.1,0.,0.,0.,.1]),x)
        np.testing.assert_allclose(a,.04)
