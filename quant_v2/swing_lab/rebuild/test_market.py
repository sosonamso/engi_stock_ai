import unittest
import numpy as np
from .test_paths import fake
from .market import forecasts
from .recovery import blend, conservative


class TestMarket(unittest.TestCase):
    def test_year_cutoff_and_future_change(self):
        db=fake(days=240)
        db.x[:,0]-=.04
        db.x[:,2]-=.04
        db.x[:,5]-=.04
        a,_=forecasts(db)
        db.net[db.ptr[100]:]*=-10.
        db.x[db.ptr[150]:]*=.1
        db.breadth[150:]*=.1
        b,_=forecasts(db)
        for k,v in a.items():
            np.testing.assert_allclose(v[120:150],b[k][120:150],atol=1e-9)
        self.assertGreater(np.max(abs(a['extended'][180:]-b['extended'][180:])),.001)

    def test_disjoint_sleeves_and_filter(self):
        self.assertEqual(blend([True,False],[[1,2],[5]],[[9],[3,4]]),[[1,2],[3,4]])
        db=fake()
        db.x[:30,32]=.05
        db.x[:30,44]=np.log1p(1e10)
        db.x[0,44]=np.log1p(2.e9)
        db.x[3,32]=.07
        self.assertEqual(conservative(db,[list(range(20))])[0],[1,2,*range(4,12)])
