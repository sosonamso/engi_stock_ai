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
