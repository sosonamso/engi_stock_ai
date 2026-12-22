"""Offline tests with invented dates, tickers and prices only."""
import datetime as dt
import json
import unittest

import numpy as np

import m_candidates as m


def series(seed=0):
    levels = [7000, 11000, 20000, 12000, 11100, 21000, 19000, 19700, 20500]
    c = np.interp(np.arange(267), [0, 120, 140, 174, 211, 255, 260, 265, 266], levels)
    c[188:255] *= np.random.default_rng(seed).uniform(.94, 1.06, 67)
    c = np.minimum(c, 20950).astype(int)
    c[255] = 21000
    return c


def bar(c, segment='segment', factor=1):
    c = int(c)
    h, low = int(c * 1.03), int(c * .97)
    return (segment, factor*c, factor*c, factor*h, factor*low, c, h, low, c, 400000, 0)


def fixture(n=1, bench=None):
    keys = [(1, ('X%05d' % i).encode()) for i in reversed(range(n))]
    names = {k: 'demo' for k in keys}
    frames = []
    all_days = [dt.date(2025, 1, 1) + dt.timedelta(days=j) for j in range(600)]
    days = [d.strftime('%Y%m%d') for d in all_days if d.weekday() < 5][-267:]
    for i, c in enumerate(series()):
        quotes = dict.fromkeys(keys, bar(c))
        if bench is not None:
            quotes[m.BENCHMARK] = bar(bench if i == 266 else 10000)
        frames.append(((days[i], quotes, keys, None, None), names))
    return frames


class TestM(unittest.TestCase):
    def test_replay(self):
        out = m.scan(fixture())
        self.assertEqual((out['scanned'], out['patterns'], out['qualified']), (1, 1, 1))
        self.assertEqual(out['benchmark'], 'missing')
        item = out['items'][0]
        self.assertEqual((item['cupDays'], item['handleDays'], item['pivot']), (115, 12, 21000))
        self.assertTrue(item['risk'])
        self.assertGreaterEqual(item['up'], out['upCut'])
        self.assertEqual((item['close'], item['adjClose'], item['segment']), (20500, 20500, 'segment'))
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_rank_and_cap(self):
        out = m.scan(fixture(12))
        self.assertEqual(out['qualified'], 12)
        self.assertEqual([a['code'] for a in out['items']], ['X%05d' % i for i in range(10)])

    def test_market(self):
        weak = m.scan(fixture(bench=8999))
        self.assertEqual((weak['benchmark'], weak['items']), ('weak', []))
        ok = m.scan(fixture(bench=9000))
        self.assertEqual((ok['benchmark'], ok['qualified']), ('ok', 1))
        gap = fixture(bench=8999)
        del gap[-2][0][1][m.BENCHMARK]
        self.assertEqual(m.scan(gap)['benchmark'], 'missing')

    def test_distinct_cup(self):
        c = series()
        self.assertEqual(m.first_cup(c), (140, 255))
        later = np.r_[c, 20510]
        self.assertEqual(m.cup(later), (140, 255))
        self.assertIsNone(m.first_cup(later))
        self.assertIsNone(m.cup(np.full(267, 15000)))

    def test_window(self):
        c = series()
        a = np.array([bar(x)[5:10] for x in c])
        x = m.features(c, a[:, 1], a[:, 2], a[:, 4])
        c[-3:] += 250
        np.testing.assert_array_equal(x, m.features(c, a[:, 1], a[:, 2], a[:, 4]))
        c[-4] += 250
        self.assertFalse(np.allclose(x, m.features(c, a[:, 1], a[:, 2], a[:, 4])))
        with self.assertRaises(ValueError):
            m.scores([np.nan] * 7)
        np.testing.assert_allclose(m.scores(m.CENTER), 1 / (1 + np.exp(-m.BETA[:, 0])))

    def test_gaps(self):
        for bad in [None, False, bar(15000, segment='other'), bar(15000, factor=2)]:
            f = fixture()
            f[-100][0][1][(1, b'X00000')] = bad
            self.assertEqual(m.scan(f)['items'], [])

    def test_invalid_panel(self):
        f = fixture()
        with self.assertRaises(ValueError):
            m.scan(f[:-1])
        with self.assertRaises(ValueError):
            m.scan(f[:-1] + [f[-2]])
        f[-1][0][1][(1, b'X00000')] = bar(20500)[:6]
        with self.assertRaises(ValueError):
            m.scan(f)

    def test_both_thresholds(self):
        self.assertGreater(m.scores(m.HI)[1], m.DOWN_CUT)
        self.assertLess(m.scores(m.LO)[0], m.UP_CUT)
        self.assertGreater(m.scores(m.HI)[0], m.UP_CUT)


if __name__ == '__main__':
    unittest.main()

