import unittest
import numpy as np
from .test_features import sample
from .display import caps,portfolio
from ..rebuild.book import TESTS
from .ledger import simulate


class TestDisplayCap(unittest.TestCase):
    def test_stable_and_specific_to_signal_date(self):
        d=sample(180,10)
        d.stops=np.full(d.n,.06)
        d.x[:,44]=np.log(3e10)
        d.x[:,32]=.03
        top=np.arange(d.n).reshape(-1,10).tolist()
        top[1].reverse()
        high,c=caps(d,top)
        self.assertEqual(np.flatnonzero(high[:20]).tolist(),[8,9,10,11])
        self.assertEqual(c[8],.05)
        self.assertEqual(c[18],.1)
        b=portfolio(d,top,TESTS['strict'],None)
        self.assertEqual(b['highOnly'][0].queue,b['one'][0].queue)
        for k in ('highOnly','lowOnly'):
            v=b[k][0]
            self.assertTrue(np.array_equal(v.auction,high[v.ids] if k=='lowOnly' else ~high[v.ids]))
            out=simulate(d,[v],(2,175))
            self.assertGreater(len(out.trades),0)
            self.assertGreaterEqual(out.checks['minCash'],-.01)
