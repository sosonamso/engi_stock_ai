import unittest
import numpy as np
from types import SimpleNamespace
from ..test_orders import candle
from ..ledger import original
from .test_score_tape import history
from .liquid_placebo import Frame,controlled,benchmark,prepare,replay,METHODS


class TestControl(unittest.TestCase):
    def setUp(self):
        d,mon,pt=history()
        d.allowed[7]=True
        d.x[:,44]=np.log1p(1.e10)
        d.stops=np.full(d.n,.06)
        b=[[] for t in d.dates]
        b[7]=[70,71,72]
        self.b=original(d,b)
        t=d.t
        primary=np.zeros(d.n,bool);primary[103]=True
        liquid=(d.sid>6)&(d.t%10==0)&(d.t>=10)
        f=SimpleNamespace(only=d.t>=5,board=d.sid%2)
        self.z=SimpleNamespace(db=d,i=np.arange(d.n),t=t,orig=primary,order=d.sid.astype(float),
           orders={},liquid=liquid,mask={'base':np.zeros(d.n,bool),'liquid':liquid},
           high=liquid,f=f,mon=mon)
        self.c=prepare(self.z,self.b,(0,d.days-1))

    def test_fast_full_replay(self):
        b,rows,err=benchmark(self.c)
        self.assertLess(err,.0001)
        self.assertGreater(b['actual']['r'],b['base']['r'])
        self.assertEqual([q.k for q in rows['actual'][10][2]],[3,9,8,7])
        self.assertEqual([q.k for q in rows['value'][10][2]],[3,6,5,4])

    def test_original_shared(self):
        for k in METHODS:
            _,rows,_=replay(self.c,k,np.random.default_rng(77))
            self.assertEqual(rows[7],self.c.data[7])
            self.assertEqual(rows[10][2][0].k,3)
            for t,row in self.c.days.items():
                group=[q.k for q in rows[t][2]]
                self.assertEqual(len(set(group)),len(group))
                if k!='bydate':self.assertEqual(len(group),len(row.prefix)+len(row.basket))

    def test_disjoint_peers(self):
        for k in ('matched','near','random','sorted','closest'):
            _,rows,level=replay(self.c,k,np.random.default_rng(5))
            for t,row in self.c.days.items():
                high=set(q.k for q in row.basket)
                fake=set(q.k for q in rows[t][2])
                self.assertFalse(high&fake)
            if k in ('matched','near','closest'):self.assertEqual(level.sum(),27)

    def test_nonanticipation(self):
        candle(self.z.db,11,11500,12300,10800,11900,8)
        v=prepare(self.z,self.b,self.c.span)
        for name in ('actual','shuffle','near','matched','bydate'):
            one=replay(self.c,name,np.random.default_rng(81))[1]
            two=replay(v,name,np.random.default_rng(81))[1]
            self.assertEqual([q.k for q in one[10][2]],[q.k for q in two[10][2]])

    def test_exhaustion_counted(self):
        c=Frame((),(4,5,6),(2,),((np.array([0]),),)*3,(np.zeros(1),)*3)
        x=np.zeros(5,int)
        self.assertEqual(controlled(c,'matched',3,np.random.default_rng(8),x),(2,))
        self.assertEqual(x[4],2)
