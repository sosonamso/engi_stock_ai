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
