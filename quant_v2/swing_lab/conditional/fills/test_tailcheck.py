from dataclasses import replace
import unittest
import numpy as np
from .tailtest import (amounts,weighted_auc,rank_parts,by_day,
                       compare,report_area,summary)
from ...diagnostics import auc


class Paired(unittest.TestCase):
    def test_multiplicity(self):
        y=np.array([1,0,1,0,0,1,1,0,1,0],bool)
        rng=np.random.default_rng(9943)
        for z in [np.ones(10),rng.integers(1,4,10),rng.normal(size=10)]:
            data=rng.integers(0,4,(60,10))
            clone=data.copy()
            computed=weighted_auc(rank_parts(y,z),data)
            np.testing.assert_array_equal(data,clone)
            expected=[auc(np.repeat(y,a),np.repeat(z,a)) for a in data]
            np.testing.assert_allclose(computed,expected)
            blank=weighted_auc(rank_parts(y,z),np.array([y,~y]))
            self.assertTrue(np.isnan(blank).all())

    def test_calendar(self):
        # All relative orderings inside days are right, including ties
        # between positive examples. Pooled accuracy need not be perfect.
        t=np.repeat(np.arange(70),3)
        y=np.tile([True,False,True],70)
        z=t+.5*y
        v=by_day(y,z,t)
        self.assertEqual(v['pooled'],1.)
        self.assertEqual(v['pairs'],140)
        self.assertLess(auc(y,z),.55)
        m=report_area(y,z,t,t>=0)
        self.assertEqual(m['matched']['equal'],1.)
        test=dict(blend=z,structure=z.copy(),price=-z,full=y.astype(float))
        a=compare(y,test,t,(0,69),20,200)
        self.assertEqual(a[0]['diff'],0)
        self.assertLess(a[2]['diff'],-.4)
        self.assertEqual(summary(y,y.astype(float))['brier'],0)

    def test_targets(self):
        from .test_holdai import Response as Fixture
        fix=Fixture('test_purge')
        fix.setUp()
        paths,s=fix.sample()
        q=amounts(paths,s)
        self.assertTrue(np.isnan(q[-5:]).all())
        self.assertTrue((q[:5]<0).all())
        self.assertTrue((s.y[:5]==0).all())
