"""Numerical, causal, reproducibility and serialization checks."""
from dataclasses import replace
import unittest
from types import SimpleNamespace
import numpy as np
from .model import loss, platt, calibrate, Bundle, checked_bytes
from .events import Events
from .outcomes import PRIMARY
from .walk import annual, folds


def toy():
    t = np.arange(600)
    db = SimpleNamespace(dates=[str(20160101+i) for i in t],
                         span=lambda a,b: ((a-2016)*150,(b-2015)*150-1))
    e = Events(t,t,t,t*0.+100,t-4,t*0.+80,t)
    rng = np.random.default_rng(77)
    x = rng.normal(size=(600,6)).astype('f4')
    seq = rng.normal(size=(600,7,3)).astype('f4')
    y = (rng.normal(size=(600,4))+x[:,:4]>0).astype('f4')
    out = SimpleNamespace(fill=rng.random(size=600)>.1)
    return db,e,x,seq,y,out


class Learner(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(1717)
        x = rng.normal(size=(9,4))
        y = (x>0).astype('f8')
        _,g = loss(x,y)
        h = rng.normal(size=x.shape)
        eps = 1e-5
        self.assertAlmostEqual((loss(x+h*eps,y)[0]-loss(x-h*eps,y)[0])/(2*eps),
                               (g*h).sum(),places=7)

    def test_calibrator(self):
        p = np.linspace(.01,.99,601)
        y = np.arange(len(p))%3==0
        coef = platt(p,y)
        self.assertGreaterEqual(coef[1],0)
        q = calibrate(p,coef)
        self.assertAlmostEqual(q.mean(),y.mean(),places=6)
        self.assertTrue((np.diff(q)>=0).all())

    def test_purge_cache_and_future(self):
        db,e,x,seq,y,out = toy()
        tr,te,_ = folds(e,out.fill,450,599,10)
        self.assertLessEqual(tr.max(),439)
        self.assertEqual(te[0],450)
        def fit():
            return annual(db,e,x,seq,y,out,PRIMARY,seeds=(55,),years=range(2017,2020),
                          final=2019,epochs=2,send=lambda *a,**kw:None)
        first = fit()
        blob,_ = checked_bytes(first.latest,x[te],seq[te])
        b = Bundle.unpack(blob)
        np.testing.assert_allclose(b.predict(x[te],seq[te])[0],first.frozen[te],atol=1.e-7)
        with self.assertRaises(ValueError):
            b.predict(x[te,:3],seq[te])
        y[440:] = 1.-y[440:]
        out.fill[440:] = ~out.fill[440:]
        second = fit()
        for kind in first.prob:
            np.testing.assert_array_equal(first.prob[kind],second.prob[kind])
        np.testing.assert_array_equal(first.limits,second.limits)
