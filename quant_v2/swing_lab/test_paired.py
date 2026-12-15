from types import SimpleNamespace
import unittest
import numpy as np

from .paired import PAIRS, FIELDS, charts, contrast, detail


class PairedTest(unittest.TestCase):
    def setUp(self):
        m = 66
        a = np.ones((m, 7))
        a[:, 1:5] = (100+np.arange(m)**2)[:, None]
        a[:, 3] += 5
        a[:, 4] -= 2
        a[:, 6] = np.arange(m)+1
        self.db = SimpleNamespace(tape=a, lut=np.arange(m)[:, None],
                                  t=np.arange(60, m), sid=np.zeros(m-60, int))

    def test_last_five_intact_and_only_past_bars(self):
        db = self.db
        rows = np.arange(5)
        order = np.tile(np.arange(10, -1, -1), (6, 1))
        for fine in [False, True]:
            x = charts(db, rows, fine)
            shuffled = charts(db, rows, fine, order)
            np.testing.assert_array_equal(x[:, -1], shuffled[:, -1])
            np.testing.assert_array_equal(x[:, 10::-1], shuffled[:, :-1])
            self.assertEqual(x.shape, (5, 12, 30 if fine else 6))
            db.tape[65, 1:5] *= 1.4
            np.testing.assert_array_equal(x, charts(db, rows, fine))
            db.tape[64, 1:5] *= 1.3
            changed = charts(db, rows, fine)
            np.testing.assert_array_equal(x[:-1], changed[:-1])
            self.assertFalse(np.array_equal(x[-1], changed[-1]))

    def test_detailed_daily_prices_and_volume(self):
        bars = self.db.tape[:61][None, ...]
        x = detail(bars).reshape(60, 6)
        np.testing.assert_allclose(np.cumsum(x[:, 3]), np.log(bars[0, 1:, 2]/bars[0, 0, 2]))
        np.testing.assert_allclose(np.exp(x[:, 4]).mean(), 1.)
        np.testing.assert_allclose(detail(bars), detail(bars*10))

    def test_paired_missing_dates_and_joint_intervals(self):
        rng = np.random.default_rng(5)
        data = {k: rng.normal(size=(200, 4)) for pair in PAIRS for k in pair}
        data['dense'][:2, 0] = np.nan
        data['linear'][3, 0] = np.nan
        rows = contrast(data, 20)
        self.assertEqual(len(rows), len(PAIRS)*len(FIELDS))
        self.assertEqual(rows[0]['n'], 197)
        self.assertEqual(rows[1]['n'], 200)
        self.assertAlmostEqual(rows[0]['effect'], np.nanmean((data['dense']-data['linear'])[:, 0]))
        for row in rows:
            self.assertLessEqual(row['simultaneous'][0], row['ci'][0])
            self.assertGreaterEqual(row['simultaneous'][1], row['ci'][1])

    def test_cnn_can_distinguish_a_known_temporal_pattern(self):
        # Synthetic positive control. Same information set before and after
        # shuffling, but the ordering of two earlier pulses determines the label.
        from .network import Network, standardize
        from .diagnostics import auc
        rng = np.random.default_rng(270)
        for cols in (6, 30):
            y = rng.choice([.10, -.05], size=2500).astype('f4')
            z = rng.normal(size=(2500, 12, cols)).astype('f4')
            z[:, 2, :6] += np.sign(y)[:, None]*1.6
            z[:, 8, :6] -= np.sign(y)[:, None]*1.6
            x = np.empty((2500, 0), 'f4')
            m = Network(0, (48, 24), 184, (12, cols))
            train, test = standardize(z[:2000], z[2000:])
            m.fit(x[:2000], y[:2000], train, epochs=7, lr=.003, batch=128)
            shuffled = test.copy()
            shuffled[:, :11] = test[np.arange(500)[:, None], rng.random((500, 11)).argsort(axis=1)]
            self.assertGreater(auc(y[2000:], m.predict(x[2000:], test)[:, 0]), .90)
            self.assertLess(abs(auc(y[2000:], m.predict(x[2000:], shuffled)[:, 0])-.5), .10)

    def test_predictions_ignore_unmatured_labels_and_later_inputs(self):
        from unittest.mock import patch
        from .research import basic, fit_years
        rng = np.random.default_rng(2022)
        # 32 training sessions, of which the last 20 have immature outcomes.
        n, names = 40, 100
        db = SimpleNamespace(days=n, year=np.r_[np.full(32, 2021), np.full(8, 2022)],
                             n=n*names, t=np.repeat(np.arange(n), names),
                             dates=[str(i) for i in range(n)], ptr=np.arange(n+1)*names,
                             net=rng.normal(size=n*names)*.05, sl=lambda t:slice(t*names,(t+1)*names),
                             z=rng.normal(size=(n*names, 50)).astype('f4'))
        def predict():
            with patch('swing_lab.research.emit'):
                return fit_years(db, [('dense', basic, (64, 32, 16), 3, False)],
                                 epochs=2, first=2022, last=2022)[0]['dense'][db.sl(32)]
        early = predict()
        self.assertTrue(np.isfinite(early).all())
        db.net[12*names:] = 10.
        db.z[33*names:] *= 100
        np.testing.assert_array_equal(early, predict())
