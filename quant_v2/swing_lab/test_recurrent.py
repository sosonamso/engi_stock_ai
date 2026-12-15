import unittest
import numpy as np

from .recurrent import Recurrent
from .network import loss_grad
from .diagnostics import auc


class RecurrentChecks(unittest.TestCase):
    def test_finite_difference_every_recurrent_parameter(self):
        rng = np.random.default_rng(719)
        x = rng.standard_normal((7,3))
        z = rng.standard_normal((7,9,4))
        y = np.array([.1,-.09,.05,-.06,-.2,.13,-.01])
        for kind in ('lstm','gru'):
            m = Recurrent(3,(6,5),883,(9,4),kind,3)
            out, cache = m.forward(x,z)
            _, dy = loss_grad(out,y)
            for param, grad in zip(m.params,m.backward(cache,dy)):
                for i in range(param.size):
                    old = param.flat[i]
                    param.flat[i] = old+1.e-5
                    hi = loss_grad(m.forward(x,z)[0],y)[0]
                    param.flat[i] = old-1.e-5
                    lo = loss_grad(m.forward(x,z)[0],y)[0]
                    param.flat[i] = old
                    self.assertAlmostEqual(grad.flat[i],(hi-lo)/2.e-5,places=6)

    def test_order_sensitive_signal_and_no_state_leak(self):
        rng = np.random.default_rng(630)
        n = 1150
        x = np.empty((n,0))
        y = rng.choice([.12,-.07],n)
        z = rng.normal(0,.4,(n,9,3))
        z[:,1,:] += np.sign(y)[:,None]*2
        z[:,6,:] -= np.sign(y)[:,None]*2
        for kind in ('lstm','gru'):
            m = Recurrent(0,(12,8),184,(9,3),kind,8)
            loss = m.fit(x[:900],y[:900],z[:900],epochs=8,batch=100,lr=.006)
            p = m.predict(x[900:],z[900:])[:,0]
            self.assertLess(loss[-1],loss[0])
            self.assertGreater(auc(y[900:],p),.92)
            np.testing.assert_allclose(p[:10],m.predict(x[900:910],z[900:910])[:,0])
            rev = z[900:,::-1]
            self.assertLess(auc(y[900:],m.predict(x[900:],rev)[:,0]),.2)
