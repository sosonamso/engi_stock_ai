from unittest import TestCase
from unittest.mock import patch
import numpy as np
from .unseen import weighted,splitfit
from .recognize import average_precision
from .test_calendar import demo,sample
from ..pullback.metrics import auc


class CrossCompany(TestCase):
    def test_weighted(self):
        rng=np.random.default_rng(19)
        y=rng.integers(0,2,(42,)).astype(bool)
        p=rng.integers(0,7,(42,)).astype(float)
        g=np.arange(42)%5
        w=rng.integers(0,4,(20,5))
        for value,row in zip(weighted(y,p,g,w),w):
            a,b=np.repeat(y,row[g]),np.repeat(p,row[g])
            self.assertAlmostEqual(value[0],100.*average_precision(a,b))
            self.assertAlmostEqual(value[1],auc(a,b))

    def test_exclusion(self):
        db=demo(6,2400)
        q=sample(db)
        y=np.tile(((q.t%5)<2)[:,None],(1,4)).astype('f4')
        # Test that changing a withheld name's labels cannot alter any of
        # its predictions, including the prior calibration or selection.
        def fake(db,e,eligible,y,z,k,**kw):
            v=np.repeat(eligible.astype(float)[:,None,None,None],4,3)
            v[:]=(.2+y[eligible,0].mean()*.5)+np.arange(len(e))[:,None,None,None]*1.e-6
            v[db.db.year[e.t]<2019]=np.nan
            return v
        with patch('swing_lab.multiscale.unseen.train',fake),patch('swing_lab.multiscale.unseen.emit'):
            a=splitfit(db,q,y,None,'unit')
            ix=q.sid%3==1
            other=y.copy()
            other[ix]=0
            b=splitfit(db,q,other,None,'unit')
            for v,u in zip(a,b):
                np.testing.assert_allclose(v[ix],u[ix],equal_nan=True)
            self.assertTrue(np.isfinite(a[0][db.year[q.t]>=2024]).all())
