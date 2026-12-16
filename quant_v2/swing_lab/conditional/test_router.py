from dataclasses import replace
from types import SimpleNamespace
import unittest
import numpy as np
from .test_features import sample
from .ledger import original,simulate
from .bplace import stop,flatix
from .router import annual


class Preopen(unittest.TestCase):
    def test_training_boundary(self):
        dates=['%d%04d'%(y,j+101) for y in range(2016,2027) for j in range(250)]
        db=SimpleNamespace(dates=dates,year=np.array([int(d[:4]) for d in dates]))
        t=np.arange(len(dates))
        rng=np.random.default_rng(23)
        x=rng.normal(size=(len(t),5))
        y=rng.normal(size=(len(t),2))
        z,checks=annual(db,t,{'x':x},y)
        self.assertTrue(all(r['maturity']<r['cutoff'] for r in checks))
        y[t>=980]+=1000
        w,_=annual(db,t,{'x':x},y)
        np.testing.assert_allclose(z['x'][1000:1250],w['x'][1000:1250])
        self.assertGreater(np.mean(np.abs(z['x'][1250:]-w['x'][1250:])),1.)
    def test_exact_replay(self):
        d=sample(160,5)
        d.x[:,44]=np.log(5e9)
        d.stops=np.full(d.n,.07)
        grid=np.arange(d.n).reshape(-1,5)
        ix=flatix(grid)
        opening=original(d,grid)
        bid=stop(d,ix)
        for switch,ref in [(True,opening),(False,bid)]:
            policy=replace(bid,auction=np.full(len(ix),switch))
            a=simulate(d,[policy],(0,150))
            b=simulate(d,[ref],(0,150))
            self.assertEqual(a.offered,b.offered)
            np.testing.assert_allclose(a.nav,b.nav,atol=.001)

    def test_uncertainty(self):
        from .realization import sample,point
        a=np.log(np.array([[1.,1.1,.9,1.15]]))
        rate,dd=point(a,1)
        self.assertAlmostEqual(dd[0],-10.)
        self.assertAlmostEqual(rate[0],13.85)
        y=np.tile(a.ravel(),100)
        ci=sample(y,y,1.5,20,count=125)
        np.testing.assert_equal(ci['interval'][:,4:],np.zeros((3,2)))

    def test_probability(self):
        from .prediction import logit
        xx=np.tile(np.array([[-1.,1.],[1.,1.]]),(100,1))
        y=xx[:,0]>0
        z=logit(xx,y.astype(float),xx)
        self.assertTrue(np.all((z>0)&(z<1)))
        self.assertGreater(z[1],.75)
        self.assertAlmostEqual(z[0]+z[1],1.)
