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

    def test_routing_sparse_and_out_of_order(self):
        d=sample(160,17)
        d.stops=np.full(d.n,.06)
        d.x[:,44]=np.log(7e10)
        d.x[:,32]=np.tile(np.arange(17)*.002,d.days)
        top=[r[[15,1,14,2,13,3,12,4,11,5]].tolist() if t%3==0 else []
             for t,r in enumerate(np.arange(d.n).reshape(-1,17))]
        book=portfolio(d,top,TESTS['strict'],None)
        full=book['B'][0]
        part=book['one'][0]
        np.testing.assert_array_equal(part.cap,full.cap[part.ids])
        np.testing.assert_array_equal(part.cap[:4],[.05,.10,.05,.10])
        from dataclasses import replace
        with self.assertRaises(ValueError):replace(part,cap=full.cap)
        a=simulate(d,[part],(0,d.days-1))
        b=simulate(d,[replace(part,cap=lambda k:full.cap[k])],(0,d.days-1))
        np.testing.assert_equal(a.nav,b.nav)
