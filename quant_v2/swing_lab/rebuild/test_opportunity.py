import unittest
import numpy as np
from .test_paths import fake
from .opportunity import estimate_log,neighbors,estimate_day
from .horizon_fit import estimate,OBJECTIVES


class TestOpportunity(unittest.TestCase):
    def test_identical_reference_and_new_year_responses(self):
        db=fake()
        def cache(t):return db.z[db.sl(t),:3],('a','b','c'),2
        p,logscore=estimate_log(db,first=2016,cache=cache)
        x=estimate(db,parts=('union',),cache=cache)['union'][:,OBJECTIVES.index('payoff')]
        np.testing.assert_allclose(p,x,rtol=1e-6,atol=1e-8)
        db.net[db.ptr[30]:]*=-2
        q,z=estimate_log(db,first=2016,cache=cache)
        np.testing.assert_array_equal(logscore[:db.ptr[75]],z[:db.ptr[75]])
        self.assertGreater(abs(logscore[db.ptr[75]:]-z[db.ptr[75]:]).max(),.001)

    def test_maturity_no_duplicate_month_and_no_future(self):
        rng=np.random.default_rng(12)
        x=rng.normal(size=(400,5));y=rng.normal(size=(400,2))
        months=np.arange(len(x))//16
        selected=neighbors(x,months,np.arange(299),320)
        self.assertEqual(len(selected),len(set(months[selected])))
        p=estimate_day(x,months,y,320)
        y[300:]+=10
        x[321:]+=22
        np.testing.assert_array_equal(estimate_day(x,months,y,320),p)
        self.assertEqual(len(p),6)
        y[:300]+=1
        self.assertGreater(estimate_day(x,months,y,320)[0],p[0]+.99)

    def test_fixed_underpowered_history(self):
        with self.assertRaises(ValueError):
            estimate_day(np.ones((50,5)),np.zeros(50),np.ones((50,2)),47)
