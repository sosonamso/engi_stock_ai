import unittest
import numpy as np
from types import SimpleNamespace
from .hybrid import ranked_rows, same_n, summarize_day


class HybridChecks(unittest.TestCase):
    def test_rank_is_causal_and_stable(self):
        t = np.repeat([0,2,3],10)
        ix = np.arange(30)+75
        table = SimpleNamespace(t=t,indices=ix)
        s = np.r_[np.full(10,np.nan),[.5,.6,.4,.7,.6,.59,.4,.3,.2,.1],np.arange(10)]
        picks = ranked_rows(table,s,4,10,.6)
        self.assertEqual(picks,[[],[],[88,86,89],list(range(104,95,-1))])
        base = [ix[:10],[],ix[10:20],ix[20:]]
        self.assertEqual(same_n(base,picks)[2],[85,86,87])
        self.assertEqual(ranked_rows(table,s,4)[2],[88,86,89,90,85])

    def test_stock_selection_and_market_move(self):
        y = np.arange(10,dtype=float)*.01-.045
        np.testing.assert_allclose(summarize_day(y,y),[1,1,5,100,5,100,2.5])
        v = summarize_day(y+.3,y)
        self.assertTrue(np.isnan(v[0]))
        self.assertAlmostEqual(v[4],5.)
        y[0] = np.nan
        self.assertFalse(np.isfinite(summarize_day(y,y)).any())

    def test_account_output_contains_rule_and_count_even_when_no_orders(self):
        from contextlib import redirect_stdout
        import io, json
        from .test_account import fixture, bar
        from .contest import accounts
        db = fixture({1:bar(100,120,120)},n=90)
        for orders, count in (([[0]] + [[]]*89, 1), ([[]]*90,0)):
            with redirect_stdout(io.StringIO()) as output:
                accounts(db,'candidate',orders,'stock',targets=True)
            result = [json.loads(line.split(' ',2)[2]) for line in output.getvalue().splitlines()]
            data = [r for r in result if r['period']=='main' and r['test']=='std']
            self.assertEqual([r['target'] for r in data],[count]*3)
            self.assertEqual([r['exitRule'] for r in data],['all15','all13','all10'])
            self.assertEqual([r['signalDays'] for r in data],[count]*3)
