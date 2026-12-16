import unittest
from types import SimpleNamespace
import numpy as np
from .decompose import decomposition, intervals, calendar, components, correlation


class TestAttribution(unittest.TestCase):
    def test_balanced_pool_with_reversal(self):
        # Strong day effect, perfectly wrong within each day.
        x=np.array([[-10,-9],[-8,-7],[3,4],[10,11],[14,15]],float)
        y=x[:,::-1]
        year=np.array([2021,2021,2022,2022,2022])
        result=decomposition(x,y,year)
        self.assertGreater(result['pooled'],.98)
        self.assertAlmostEqual(result['component'][2],-1.)
        self.assertAlmostEqual(result['calendar'],1.)
        self.assertAlmostEqual(sum(result['contribution']),result['pooled'])
        self.assertLess(result['contribution'][2],0)
        self.assertAlmostEqual(sum(result['actual']),1.)
        z=intervals(x,y,np.array([5,10,30,33,45]),(5,52),10,300)
        np.testing.assert_allclose(z[:,2],-1.)
        # Resamples of just one distinct date retain only the reversed pair.
        self.assertAlmostEqual(z[0,0],-1.)
        self.assertGreater(z[1,0],.98)
        np.testing.assert_allclose(z[:,1],1.)

    def test_uncentered_moments(self):
        rng=np.random.default_rng(755)
        labels=np.array([1]*17+[2]*40+[3]*7)
        x=rng.normal(5,3,(64,10))
        y=rng.normal(-1,8,(64,10))
        a=decomposition(x,y,labels)
        self.assertAlmostEqual(a['pooled'],correlation(x,y))
        np.testing.assert_allclose(sum(components(x,labels)),x-x.mean())
        same=intervals(x,y,np.arange(64),(0,63),64,50)
        np.testing.assert_allclose(same[:,0],a['pooled'])
        np.testing.assert_allclose(same[:,1],a['calendar'])
        np.testing.assert_allclose(same[:,2],a['component'][2])
        with self.assertRaises(ValueError):decomposition(x,np.full_like(y,np.nan),labels)

    def test_zero_and_no_filter_leak(self):
        db=SimpleNamespace(days=6,year=np.array([2018,2019,2019,2020,2020,2021]))
        table=SimpleNamespace(t=np.repeat([0,1,2,5],10))
        ev=np.zeros(40)
        ev[:10]=np.nan
        ev[12]=.1
        ev[20]=.05
        ev[21]=-.05
        ev[-1]=-.1
        self.assertEqual(np.flatnonzero(calendar(db,table,ev)).tolist(),[1])
        ev[31]=np.nan
        with self.assertRaises(ValueError):calendar(db,table,ev)
