from types import SimpleNamespace
import unittest
import numpy as np

from .network import Network, loss_grad, sample, expected, standardize


class Gradients(unittest.TestCase):
    def test_every_layer_against_finite_differences(self):
        rng = np.random.default_rng(80)
        x = rng.normal(size=(7, 4))
        seq = rng.normal(size=(7, 12, 5))
        y = np.array([-.11, .15, .06, -.2, .27, -.03, -.13])
        for hidden, path in [((), None), ((8, 4), None), ((7,), seq)]:
            m = Network(4, hidden, 30, (12, 5) if path is not None else None, np.float64)
            out, cache = m.forward(x, path)
            _, dy = loss_grad(out, y)
            grads = m.backward(cache, dy)
            def obj():
                return loss_grad(m.forward(x, path)[0], y)[0]
            for p, g in zip(m.params, grads):
                for i in rng.choice(p.size, min(9, p.size), replace=False):
                    old = p.flat[i]
                    p.flat[i] = old+1.e-6
                    hi = obj()
                    p.flat[i] = old-1.e-6
                    lo = obj()
                    p.flat[i] = old
                    self.assertAlmostEqual((hi-lo)/2.e-6, g.flat[i], places=6)

    def test_learns_nonlinearity(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(3500, 6)).astype('f4')
        y = np.where(x[:, 0]*x[:, 1] > 0, .11, -.05).astype('f4')
        m = Network(6, (24, 16), 32)
        losses = m.fit(x[:3000], y[:3000], epochs=14, batch=128, lr=.004)
        self.assertLess(losses[-1], losses[0])
        p = m.predict(x[3000:])
        self.assertGreater(((p[:, 0] > .5) == (y[3000:] > 0)).mean(), .90)
        self.assertTrue((p[:, 1:3] > 0).all())
        self.assertTrue((expected(p)[1] <= expected(p)[0]).all())

    def test_year_boundary_and_scaling(self):
        db = SimpleNamespace(days=100, year=np.repeat([2018, 2019], 50),
                             t=np.repeat(np.arange(100), 100), ptr=np.arange(101)*100,
                             net=np.zeros(10000), sl=lambda t: slice(100*t, 100*t+100))
        ids = sample(db, 2019)
        self.assertEqual(len(ids), 30*96)
        self.assertEqual(db.t[ids].max(), 29)
        a, b = standardize(np.array([[0., 0], [2., 0]]), np.array([[22., 3.]]))
        np.testing.assert_array_equal(a[:, 0], [-1, 1])
        np.testing.assert_array_equal(b[0], [5, 5])

class Ranking(unittest.TestCase):
    def test_pairwise_center(self):
        from .relative import center
        a = np.arange(24).reshape(6, 4).astype(float)
        np.testing.assert_allclose(center(a, 3), center(center(a, 3), 3))
        np.testing.assert_allclose(center(a, 3), center(a+np.repeat([10, -10], 3)[:, None], 3))


class NumericalRepeat(unittest.TestCase):
    def test_repeat_reports_changes_and_rejects_invalid_results(self):
        from unittest.mock import patch
        from .evaluate import neural_replication
        with patch('swing_lab.evaluate.emit') as sink:
            data = dict(n=3, win=100/3, avg=.1)
            self.assertTrue(neural_replication('check', 'main', data, dict(n=3, win=33.33333)))
            self.assertFalse(neural_replication('check', 'main', data, dict(n=4, avg=.3)))
            self.assertEqual(sink.call_args.kwargs['matched'], 0)
            self.assertEqual(sink.call_args.kwargs['observed'], dict(n=3, avg=.1))
            with self.assertRaises(AssertionError):
                neural_replication('check', 'main', dict(data, avg=np.nan), dict(avg=.1))
