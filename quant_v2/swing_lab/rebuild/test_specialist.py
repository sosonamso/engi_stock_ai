from contextlib import redirect_stdout
from io import StringIO
import unittest
import numpy as np

from .test_paths import fake
from .specialist import models, response, regimes


def sample():
    db=fake(days=240)
    db.z=np.random.default_rng(3).uniform(-1,1,(len(db.t),50))
    db.stops=np.full(db.n,.07)
    db.tax=np.full(db.days,.002)
    return db


class TestSpecialist(unittest.TestCase):
    def test_embargo(self):
        db=sample()
        with redirect_stdout(StringIO()):
            a=models(db)
            db.net[db.ptr[99]:]*=-1.
            db.utility[db.ptr[99]:]*=-1.
            db.tape[db.lut[120:,:],1:5]*=.9
            b=models(db)
        for k in a:
            np.testing.assert_array_equal(a[k][db.ptr[120]:db.ptr[180]],b[k][db.ptr[120]:db.ptr[180]])
            self.assertGreater(np.max(abs(a[k][db.ptr[180]:]-b[k][db.ptr[180]:])),.001)

    def test_segment_and_relative_targets(self):
        db=sample()
        db.tape[db.lut[50,0],0]=2.
        keep,y=response(db,49)
        self.assertFalse(keep[0])
        np.testing.assert_allclose(y.mean(0),0.,atol=1e-9)
        db.breadth[:4]=[[.3,.5],[.31,.44],[.31,.44],[.6,.45]]
        np.testing.assert_array_equal(regimes(db)[:4],[2,0,2,1])

    def test_moments_reuse_and_threshold(self):
        from .specialist import collect_moments
        from .resilience import blueprint
        db=sample()
        db.allowed=db.breadth[:,0]>=.5
        db.top=lambda z,n,allowed:[list(range(t*88,t*88+n)) if allowed[t] else [] for t in range(db.days)]
        a=collect_moments(db,False)
        one=models(db,False,history=a,trace=False)
        two=models(db,False,trace=False)
        for k in one:np.testing.assert_array_equal(one[k],two[k])
        for name,gate in [('dual',db.allowed),('warm',db.allowed&(db.breadth[:,0]>db.breadth[:,1]))]:
            rows=blueprint(db,one['special'][:,1],name).orders
            np.testing.assert_array_equal([bool(v) for v in rows],(a[0]==0)|gate)
