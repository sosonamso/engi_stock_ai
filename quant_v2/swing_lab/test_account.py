"""Synthetic prices only. Check both the event simulator and vectorized labels."""
from datetime import date, timedelta
from types import SimpleNamespace
import unittest

import numpy as np
from .account import simulate, EXITS, Rule, matched
from .data import training_targets, FEE, SLIP
from .evaluate import uncertainty


def bar(op=100, cl=100, high=100, low=100, segment=1):
    return (segment, op, cl, max(op, cl, high), min(op, cl, low), op, 1000)


def fixture(changes, n=23):
    tape = np.array([changes.get(i, bar()) for i in range(n)], float)
    return SimpleNamespace(tape=tape, dates=[(date(2024, 1, 2)+timedelta(days=i)).strftime('%Y%m%d')
                           for i in range(n)], sid=np.array([0]*n), t=np.arange(n), stops=np.full(n, .08),
                           lut=np.arange(n)[:, None], tax=np.full(n, .002), span=lambda x, y: (0, n-1))


def run(db, name='B', **kw):
    return simulate(db, [[0]]+[[]]*(len(db.t)-1), (2024, 2024), EXITS[name], **kw)


class TestAccount(unittest.TestCase):
    def test_target_before_close_and_pending_before_high(self):
        a = run(fixture({1: bar(100, 90, 116)})).trades[0]
        self.assertEqual((a.reason, a.end), ('target', 1))
        b = run(fixture({1: bar(100, 92), 2: bar(88, 112, 117)})).trades[0]
        self.assertEqual((b.reason, b.end), ('stop', 2))
        self.assertLess(b.pnl, -.12)

    def test_partial_sales_and_gap(self):
        db = fixture({1: bar(100, 105, 115), 2: bar(135, 130, 137)})
        r = run(db, 'half30')
        self.assertEqual(len(r.trades), 1)
        u = r.trades[0]
        a = u.qty//2
        np.testing.assert_allclose(u.proceeds, (115*a+135*(u.qty-a))*(1-SLIP)*(1-FEE-.002))
        self.assertAlmostEqual(r.nav[-1]-r.nav[0], u.proceeds-u.cost)
        self.assertAlmostEqual(matched(db, run(db), EXITS['half30'])[0], u.pnl)
        self.assertEqual(run(db, 'thirds').trades[0].end, 2)

    def test_stop_and_delay(self):
        db = fixture({1: bar(100, 112, 117), 2: bar(110, 99, 111), 3: bar(96)})
        r = run(db, 'halfBE').trades[0]
        self.assertEqual((r.reason, r.end), ('trail', 3))
        self.assertLess(r.pnl, .055)
        self.assertEqual(run(db, 'trail5').trades[0].end, 3)
        self.assertEqual(run(db, 'trailATR').trades[0].end, 3)
        self.assertEqual(run(db, 'stale5').trades[0].end, 1)
        self.assertEqual(run(fixture({}), 'stale5').trades[0].end, 6)
        self.assertEqual(run(fixture({1: bar(129)})).trades, [])

    def test_horizon_and_break(self):
        self.assertEqual(run(fixture({21: bar(117)})).trades[0].end, 20)
        z = run(fixture({3: bar(segment=2), 4: bar(115)})).trades[0]
        self.assertEqual((z.reason, z.end), ('break', 20))
        self.assertLess(z.pnl, -.3)
        u = run(fixture({1: bar(100, 91), 2: bar(64, 64, 64, 64), 3: bar(60)})).trades[0]
        self.assertEqual((u.reason, u.end), ('stop', 3))

    def test_training_labels_match_execution(self):
        for updates in [{}, {1: bar(105, 110, 118)}, {5: bar(100, 90), 6: bar(95)},
                        {3: bar(segment=0)}, {2: bar(117, 100)}, {1: bar(100, 91, 115)}]:
            db = fixture(updates)
            _, n = training_targets(db.lut[1:21], db.tape, np.ones(1), np.array([100]), db.stops[:1], db.tax[1:21])
            self.assertAlmostEqual(n[0], run(db).trades[0].pnl)

    def test_bid_priority_and_intra_day_ambiguity(self):
        db = fixture({1: bar(100, 99, 121, 96)})
        a = run(db, limit=.03)
        self.assertEqual((a.offered, a.late, a.trades[0].end), (1, 1, 20))
        self.assertLess(a.trades[0].pnl, .04)
        self.assertFalse(run(fixture({}), limit=.03).trades)
        # An unfilled order uses the only slot. A lower rank cannot replace it.
        db = fixture({})
        db.sid[1], db.t[1] = 1, 0
        db.lut = np.column_stack([db.lut, db.lut])
        db.lut[1, 1] = 5
        db.tape[5] = bar(97, 100, 104, 90)
        orders = [[0, 1]] + [[]]*22
        r = simulate(db, orders, (2024, 2024), limit=.03, slots=1)
        self.assertEqual((r.offered, len(r.trades)), (1, 0))

    def test_risk_limit(self):
        d = fixture({2: bar(115)})
        a = run(d, risk_budget=.004)
        self.assertLessEqual(a.trades[0].cost, 5e6)
        self.assertAlmostEqual(a.nav[-1], run(d, unit=lambda i: .05).nav[-1])

    def test_block_intervals(self):
        a = run(fixture({2: bar(110, 114, 115)}, 88))
        self.assertEqual(uncertainty({'B': a}, a, 20)['B']['delta'], 0.)
