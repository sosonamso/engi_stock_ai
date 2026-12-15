import unittest
import numpy as np
from .stages import STAGES, execute, describe, fixed_result, low_atr, gated
from .test_account import fixture, bar
from .account import matched


class StopTests(unittest.TestCase):
    def test_grid_compares_first_exit_only(self):
        db = fixture({1:bar(100,108,113),2:bar(99,90),3:bar(90,90)})
        orders = [[0]]+[[] for _ in range(22)]
        r = {mode:execute(db,orders,'main',rule=rule) for mode,rule in STAGES.items()}
        self.assertEqual(r['all13'].trades[0].end,1)
        self.assertLess(r['all15'].trades[0].pnl,0)
        self.assertGreater(r['all13'].trades[0].pnl,r['all10'].trades[0].pnl)
        self.assertLess(r['half13'].trades[0].pnl,r['all13'].trades[0].pnl)
        m = describe(db,r['half13'],rule=STAGES['half13'])
        self.assertEqual((m['n'],m['firstHit'],m['target']), (1,1,0))
        a = r['all15']
        self.assertEqual(fixed_result(a,matched(db,a,STAGES['all13']))['saved'],1)

    def test_gap_same_day_and_final_maturity(self):
        db = fixture({1:bar(100,119,131)})
        orders = [[0]]+[[] for _ in range(21)]+[[22]]
        for label in STAGES:
            r = execute(db,orders,'main','mature',STAGES[label])
            self.assertEqual(len(r.trades),1)
            self.assertEqual(r.trades[0].reason,'target')
        self.assertEqual(execute(db,orders,'main','cost',STAGES['half13']).trades[0].end,1)

    def test_historical_order_unchanged(self):
        db = fixture({})
        db.x = np.zeros((10,50))
        db.x[:,32] = [3,4,10,6,1,8,5,2,9,7]
        rows = [list(range(10)),[]]
        self.assertEqual(low_atr(db,rows),[[0,1,3,4,5,6,7,9],[]])
        self.assertEqual(gated(rows,[False,True]),[[],[]])

    def test_rolling_excludes_short_windows_and_prior_orders(self):
        from .exit_stability import monthly_windows, rolling
        db = fixture({1:bar(100,115,115)},n=92)
        windows = monthly_windows(db.dates,0,91,32)
        self.assertEqual(windows,[(0,31),(30,61),(59,90)])
        v = rolling(db,[[0]]+[[]]*91,10,windows,STAGES['all15'])
        self.assertEqual([r[4] for r in v],[1,0,0])

    def test_same_entries_attribute_saved_and_forgone_payoff(self):
        from .exit_stability import passage
        db = fixture({1:bar(100,112,113),2:bar(100,116,117),3:bar(100,91,113),4:bar(89,90)})
        r = execute(db,[[0],[],[2]]+[[]]*20,'main')
        v = passage(db,r,'all13')
        self.assertEqual((v['n'],v['hit'],v['follow'],v['loss'],v['savedDays']),(2,2,1,1,1))
        m = fixed_result(r,matched(db,r,STAGES['all13']))
        self.assertAlmostEqual(v['uplift']+v['haircut'],m['delta'])
