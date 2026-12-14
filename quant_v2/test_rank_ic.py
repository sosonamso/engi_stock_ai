"""Offline cross-checks with synthetic instruments and independent scalar formulas."""
import unittest
import itertools
import numpy as np
import rank_ic as r


class Tests(unittest.TestCase):
    def test_labels(self):
        start = {k:('s',1,1) for k in 'abcdefg'}
        a = {k:('s',10,11) for k in start}
        a.update(c=None,d=False)
        b = {k:('s',10,12) for k in start}
        del a['b']
        del b['e']
        b.update(f=('new',11,12),g=None)
        v,n = r.outcome(('',start,list(start),None,None),('',a),('',b))
        np.testing.assert_allclose(v,[.2,0,0,np.nan,np.nan,np.nan,np.nan])
        self.assertEqual(n,2)

    def test_ranks(self):
        x = np.array([[3,1,3],[4,1,1],[1,1,3],[3,1,2]])
        np.testing.assert_equal(r.ranks(x),[[2.5,2.5,3.5],[4,2.5,1],[1,2.5,3.5],[2.5,2.5,2]])
        self.assertTrue(np.isnan(r.units(x)[:,1]).all())

    def test_coverage(self):
        n=120
        a=np.arange(n,dtype=float)
        x=np.column_stack([a,a,-a,a*0])
        x[:21,1]=np.nan
        g=r.groups(a%2,a)
        np.testing.assert_array_equal(np.bincount(g),np.full(10,12))
        o=r.evaluate(x,g,a%24,r.profile(x))
        self.assertTrue(np.isnan(o[[1,3]]).all())
        self.assertAlmostEqual(o[0,0],-o[2,0])
        b=r.evaluate(x[:99],g[:99],a[:99],r.profile(x[:99]))
        self.assertTrue(np.isnan(b).all())

    def test_sensitivity(self):
        rng=np.random.default_rng(123)
        x=rng.normal(size=(180,3))
        y=rng.normal(0,.03,len(x))
        g=r.groups(np.arange(180)%2,x[:,1])
        idx=[np.argmin(x[:,0]),np.argmax(x[:,0]),10]
        y[idx]=np.nan
        p=r.profile(x)
        a=r.evaluate(x,g,y,p)
        cases=[]
        for scenario in itertools.product([-1.,1.],repeat=3):
            v=y.copy()
            v[idx]=scenario
            b=r.evaluate(x,g,v,p)
            cases.append(b[:,11]-b[:,2])
        np.testing.assert_allclose(a[:,14],np.min(cases,axis=0),atol=1e-14)
        np.testing.assert_allclose(a[:,15],np.max(cases,axis=0),atol=1e-14)

    def test_summary(self):
        a=np.random.default_rng(456).normal(size=(70,3))
        a[10,1]=np.nan
        mu,se,t,p=r.hac(a)
        for j,x in enumerate(a.T):
            n=np.isfinite(x).sum()
            z=np.nan_to_num(x-np.nanmean(x))
            v=sum(z[i]*z[k]*max(0,1-abs(i-k)/21) for i in range(70) for k in range(70))
            self.assertAlmostEqual(se[j]**2,v/(n*(n-1)))
        np.testing.assert_allclose(r.by(np.array([.02,.01,.9])),[.055,.055,1.])

    def test_dates(self):
        dates=['201812%02d'%i for i in range(1,24)]+['201901%02d'%i for i in range(1,24)]
        keys=list(range(105))
        rng=np.random.default_rng(78)
        def f(i,d):
            price={k:('s',10.,10+i*k/100) for k in keys}
            x=rng.normal(size=(105,3))
            return d,price,keys,x,np.arange(105)%10
        logs,skips,pairs=r.analyse(f(i,d) for i,d in enumerate(dates))
        for h,n in [(5,18),(10,13),(20,3),(11,12)]:
            self.assertEqual(len(logs[h]),n*2)
            self.assertEqual(skips[h],[105*h,105*h,0])
            self.assertEqual(logs[h][0][1],dates[h])
            self.assertTrue(all(r.era(s)==r.era(e) for s,e,*_ in logs[h]))


if __name__=='__main__':
    unittest.main()
