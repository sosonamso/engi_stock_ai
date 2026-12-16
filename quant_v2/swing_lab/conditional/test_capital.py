import unittest
from types import SimpleNamespace
import numpy as np
from .test_features import sample
from .display import portfolio
from .capital import cut,bridge,M
from .ledger import simulate
from ..rebuild.book import TESTS


class Capital(unittest.TestCase):
    def test_prior_close(self):
        r=SimpleNamespace(nav=M*np.array([1.,2.,4.,3.,9.]),exposure=np.array([0.,.3,.7,.5]),
                          t0=20,last=23)
        z=cut(r,21,22)
        self.assertEqual(z,dict(start=2.,total=50.,dd=-25.,exposure=50.))
        for i,j in ((22,21),(18,19),(20,24)):
            with self.assertRaises(ValueError):cut(r,i,j)

    def test_carry_bridge(self):
        d=sample(160,10)
        d.stops=np.full(d.n,.06)
        d.x[:,44]=np.log(2.2e9)
        d.x[:,32]=.03
        top=np.arange(d.n).reshape(-1,10).tolist()
        books=portfolio(d,top,TESTS['strict'],None)
        for k in ('B','one'):
            r=simulate(d,books[k],(0,d.days-1),capital=300*M)
            a,b=80,d.days-10
            v=bridge(d,books[k],r,a,b)
            self.assertEqual(v['carry']['start'],r.nav[a]/M)
            self.assertEqual(v['fresh']['start'],100.)
            self.assertAlmostEqual(v['carry']['total']-v['fresh']['total'],
                                   v['capital']+v['permission']+v['seats'])
            f=simulate(d,books[k],(a,b+1))
            np.testing.assert_equal(v['fresh'],cut(f,a,b))
            with self.assertRaises(ValueError):bridge(d,books[k],r,0,b)
