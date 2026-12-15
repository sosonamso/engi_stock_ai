"""No trading data. Verify information boundaries and centered target fits."""
from types import SimpleNamespace
import unittest
import numpy as np

from .paths import features, peers
from .horizon_fit import outcomes,estimate,fit


def fake(n=88,days=100):
    rng=np.random.default_rng(181)
    idx=np.arange(n*days).reshape(days,n)
    cl=np.exp(np.cumsum(rng.normal(0,.025,idx.shape),0))*100
    op=cl*np.exp(rng.normal(0,.01,idx.shape))
    dat=np.stack([np.ones_like(cl),op,cl,np.maximum(op,cl)+.1,
                  np.minimum(op,cl)-.1,op,rng.uniform(10,100,idx.shape)],axis=-1)
    x=rng.uniform(.01,.07,(n*days,50))
    return SimpleNamespace(n=n*days,t=np.repeat(np.arange(days),n),lut=idx,tape=dat.reshape(-1,7),
                 year=np.repeat(np.arange(2014,2018),days//4),first=2016,
                 ptr=np.arange(days+1)*n,breadth=rng.uniform(0,1,(days,2)),
                 x=x,z=rng.normal(size=(n*days,4)),sl=lambda t:slice(t*n,t*n+n),days=days,
                 net=rng.normal(0,.05,n*days),utility=rng.normal(0,.05,n*days),sid=np.tile(np.arange(n),days),
                 dates=[str(i) for i in range(days)])


class TestPaths(unittest.TestCase):
    def test_old_peers_exclude_self_and_recent(self):
        rng=np.random.default_rng(9)
        r=rng.normal(0,.01,(13,120))
        q,w=peers(r,np.eye(13))
        np.testing.assert_allclose(q.diagonal(),0)
        r[:,-5:]=rng.uniform(-.1,.1,(13,5))
        z,similarity=peers(r,np.eye(13))
        np.testing.assert_allclose(q,z)
        np.testing.assert_allclose(w,similarity)

    def test_scale_and_flat(self):
        db=fake(n=16,days=124)
        p=db.tape[db.lut[:121].T]
        v,n,k=features(p)
        p[0,:,1:5]*=2
        p[0,:,6]*=.5
        got,_,_=features(p)
        # Tied numerical low quantiles may change in other synthetic inputs.
        np.testing.assert_allclose(v,got,rtol=1e-7,atol=1e-8)
        self.assertEqual(k,81)
        self.assertEqual(len(n),118)
        u=features(np.ones_like(p))[0]
        self.assertTrue(np.isfinite(u).all())

    def test_horizon(self):
        db=fake()
        mask,y=outcomes(db,2)
        self.assertEqual(y.shape,(88,7))
        np.testing.assert_allclose(y.mean(0),0,atol=1e-8)
        db.tape[db.lut[23:,:],1:5]*=2
        np.testing.assert_allclose(outcomes(db,2)[1],y)
        db.tape[db.lut[3,3],0]=2
        self.assertFalse(outcomes(db,2)[0][3])

    def test_maturity(self):
        db=fake()
        def cache(t):
            return db.z[db.sl(t),:3],('x','y','z'),2
        a=estimate(db,cache=cache)
        # Changes to labels that finish in 2016 cannot affect 2016 predictions.
        db.net[db.ptr[30]:]*=-10
        db.utility[db.ptr[30]:]*=-10
        db.tape[db.lut[50:,:],1:5]*=1.1
        b=estimate(db,cache=cache)
        for p in a:
            np.testing.assert_array_equal(a[p][:db.ptr[75]],b[p][:db.ptr[75]])
        self.assertTrue((a['union'][db.ptr[75]:]!=b['union'][db.ptr[75]:]).any())

    def test_refit_and_variants(self):
        db=fake()
        cache=lambda t:(db.z[db.sl(t),:3],('x','y','z'),2)
        a=estimate(db,cache=cache,parts=('noGraph','noPath','union'),
                   variants={'copy':(3.,.1),'short':(2.,.05)})
        b=estimate(db,cache=cache,parts=('union',),half=2.,ridge=.05)
        np.testing.assert_allclose(a['short'],b['union'][:,5],atol=1e-7)
        np.testing.assert_allclose(a['copy'],a['union'][:,5],atol=1e-7)
