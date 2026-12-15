import unittest
from types import SimpleNamespace
import numpy as np

from .chart import candles, indicators
from .diagnostics import auc, spearman
from .network import Network, standardize


class TestChart(unittest.TestCase):
    def test_weekly_compression(self):
        a = np.ones((8, 61, 7))
        a[:, -1, 2:4] = 1.2
        x = candles(a)
        self.assertEqual(x.shape, (8, 12, 6))
        self.assertTrue((x[:, :11] == 0).all())
        np.testing.assert_allclose(x[:, -1, 3], np.log(1.2))
        np.testing.assert_allclose(x, candles(a*15))
        m = Network(0, (8, 4), 184, (12, 6))
        z = np.empty((8, 0), 'f4')
        y = np.array([-.1, .1]*4, 'f4')
        m.fit(z, y, standardize(x, x)[0], epochs=2)
        self.assertEqual(m.predict(z, x.astype('f4')).shape, (8, 4))

    def test_future_bar_cannot_change_past(self):
        a = np.ones((224, 7))
        a[:, 1:5] = 100
        db = SimpleNamespace(n=4, days=224, sl=lambda t: slice(max(t-220, 0), max(t-219, 0)),
                             sid=np.zeros(4, 'i4'), x=np.zeros((4, 50)), z=np.zeros((4, 50)),
                             tape=a, lut=np.arange(224)[:, None], year=np.repeat(2020, 224))
        seq, signals = indicators(db)
        a[-1, 1:5] *= 1.12
        seq2, signals2 = indicators(db)
        np.testing.assert_allclose(seq[:-1], seq2[:-1])
        self.assertNotEqual(seq[-1, -1, 3], seq2[-1, -1, 3])
        for k in signals:
            np.testing.assert_array_equal(signals[k][:-1], signals2[k][:-1])

    def test_auc(self):
        y = np.array([-1., 2., -3., 4.])
        self.assertAlmostEqual(auc(y, y), 1.)
        self.assertAlmostEqual(auc(y, -y), 0.)
        self.assertAlmostEqual(auc(y, y*0), .5)
        self.assertAlmostEqual(spearman(y, -y), -1.)
