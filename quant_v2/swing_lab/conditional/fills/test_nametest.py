import unittest
import numpy as np
from ..test_orders import stub
from .name_match import rotations,legacy,match,distances
from .nametest import spread


class Replacement(unittest.TestCase):
    def test_unique(self):
        order=np.array([0,1])
        remaining=np.array([2,3,4,5])
        y=np.array([0,0,1,0,0,1])
        g=np.array([2,2,2,-1,2,2])
        z={'path':np.array([[0,0,.05,.2,.3,.4],[0,0,.1,.2,.05,.3]])}
        np.testing.assert_array_equal(match(order,remaining,y,g,z,'path'),[3,4])
        np.testing.assert_array_equal(match(order,remaining,y,g,z,'sector'),[4,3])
        g[:]=-1
        np.testing.assert_array_equal(match(order,remaining,y,g,z,'sector'),[3,4])
        # With all remaining market groups different the distance takes precedence.
        y[2:]=1
        np.testing.assert_array_equal(match(order,remaining,y,g,z,'path'),[2,4])

    def test_stable(self):
        d=np.arange(100,106)
        y=np.array([0,0,0,0,1,1])
        valid=np.arange(2,6)
        dist=np.array([[1.,1.,.05,.5,.05,.25],[1.,1.,.45,.15,.2,.1]])
        fn=lambda book:legacy(d,[0,1],valid,y,book,dist)
        ix,prev,a,b=fn({100:103,101:102})
        self.assertEqual((a,b),(2,2))
        self.assertEqual(prev,{100:103,101:102})
        np.testing.assert_equal(ix,[3,2])
        ix,prev,a,b=fn({100:104,101:113})
        self.assertEqual((a,b),(2,0))
        np.testing.assert_equal(ix,[2,3])

    def test_unseen(self):
        n,m=14,63
        db=stub(n,m)
        rand=np.random.default_rng(2801)
        db.x=rand.standard_normal(db.x.shape)
        db.base=rand.standard_normal(db.n)
        db.sl=lambda t:slice(t*m,(t+1)*m)
        db.exchange_data[db.lut[:,::2],1]=1
        sector=rand.integers(-2,5,db.n)
        top=[(t*m+np.argsort(-db.base[db.sl(t)])[:10]).tolist() for t in range(n)]
        original=rotations(db,top,sector)
        db.tape[:]=np.nan
        db.x[m*10:]*=-1
        late=rotations(db,top,sector)
        for k,rows in original.queues.items():
            self.assertEqual(rows[:10],late.queues[k][:10])
            for t,row in enumerate(rows):
                self.assertEqual(len(set(row)),10)
                if k!='B':self.assertFalse(set(row)&set(top[t]))
        x=rand.normal(size=(60,50))
        z,d=distances(x,np.arange(10))
        u,v=distances(x,np.arange(10),False)
        np.testing.assert_allclose(u,z)
        for k in ('risk','path'):np.testing.assert_allclose(d[k],v[k])

    def test_weight(self):
        x=np.zeros((80,3))
        x[2::5,:]=[1.2,.7,.9]
        out=list(spread(x,(x[:,0]>0).astype(float),20,300))
        self.assertAlmostEqual(out[0]['estimate'],.5)
        np.testing.assert_allclose(out[1]['simultaneous'],[.3,.3])
        np.testing.assert_allclose(out[0]['raw'],[.5,.5])
