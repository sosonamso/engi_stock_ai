import unittest
import numpy as np
from .test_model import toy
from .payoff import utility,shrink,SHORT


class Payoff(unittest.TestCase):
    def test_shrink(self):
        a = np.linspace(-.03,.03,501)
        np.testing.assert_allclose(shrink(a,a,a),a/1.5,atol=1.e-12)
        np.testing.assert_allclose(shrink(a,-a+.005,a),.005)

    def test_unavailable_returns(self):
        db,e,x,seq,_,out = toy()
        rng = np.random.default_rng(4534)
        out.net = np.where(out.fill,rng.normal(0,.07,len(e)),np.nan)
        def estimate():
            return utility(db,e,out,x,seq,SHORT,years=range(2017,2020),epochs=1,seeds=(61,))
        a,u,p = estimate()
        out.net[440:] = -out.net[440:]
        b,v,q = estimate()
        for name in u:
            np.testing.assert_array_equal(u[name],v[name])
        for name in a:
            np.testing.assert_array_equal(a[name],b[name])
        np.testing.assert_array_equal(p,q)
