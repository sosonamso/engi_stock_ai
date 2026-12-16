from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from .events import Events
from .supply import residual, correction
from .shield import construct


class Lagged(unittest.TestCase):
    def test_offset(self):
        x = np.zeros((300,2))
        y = np.arange(300)%4==0
        p = np.full(len(x),.1)
        prob = residual(x,y,p,x,p)
        np.testing.assert_allclose(prob,.25,atol=1.e-6)
        x[:,1] = y
        fit = residual(x,y,p,x,p)
        self.assertGreater(fit[y].mean(),fit[~y].mean())

    @patch('swing_lab.pullback.supply.emit')
    def test_future_never_used_and_missing_fallback(self,log):
        t = np.arange(800)
        e = Events(t,t,t,t,t,t,t)
        rng = np.random.default_rng(770)
        signal = rng.random((len(t),20))
        p = rng.random(len(t))*.2+.1
        y = rng.random(len(t))<p
        coverage = rng.random(len(t))>.1
        db = SimpleNamespace(year=t//200+2023,span=lambda a,b:((a-2023)*200,(b-2022)*200-1))
        def fit():
            return correction(db,e,y,np.ones(len(t),bool),p,signal,coverage,20,'synthetic')
        u,v = fit()
        np.testing.assert_array_equal(u[~coverage],v[~coverage])
        y[580:] = ~y[580:]
        a,b = fit()
        np.testing.assert_array_equal(a,u)
        np.testing.assert_array_equal(b,v)

    def test_survivors_keep_b_order(self):
        t = np.repeat(np.arange(8),10)
        e = Events(np.arange(len(t)),t,t,t,t,t,t)
        rows = e.ix.reshape(-1,10).tolist()
        a,b,skip = construct(SimpleNamespace(t=t),rows,e,-e.ix)
        self.assertEqual(a.orders[0],list(range(2,10)))
        self.assertEqual(b.orders,rows)
        self.assertEqual((b.cap(0),b.cap(5)),(.05,.1))
        self.assertEqual(len(skip),16)
