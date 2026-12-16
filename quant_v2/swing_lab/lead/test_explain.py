import tempfile
from pathlib import Path
import unittest
import numpy as np

from .test_signals import launch, panel
from .signals import leadership, inverse, retests
from .explain import additions, distance, simple
from ..pullback.walk import labels
from ..pullback.outcomes import PRIMARY
from ..pullback.events import Events


class Contrast(unittest.TestCase):
    def test_features(self):
        db=launch()
        pat=retests(db,leadership(db),inverse(db))
        r,d=distance(db,pat.e)
        self.assertAlmostEqual(r[0],126/102-1)
        self.assertEqual(r[0],d[0])
        with tempfile.TemporaryDirectory() as tmp:
            db.root=Path(tmp)
            np.ones((db.n,3)).tofile(db.root/'peers')
            cols,focus=additions(db,pat)
            self.assertTrue(np.isfinite(cols).all() and not focus[0])
            self.assertFalse(cols.any())

    def test_maturity(self):
        db=panel(d=1100,n=3)
        db.year=2016+np.arange(1100)//100
        db.span=lambda a,b:(100*(a-2016),100*(b-2015)-1)
        ix=db.lut[100::2,0]
        t=db.t[ix]
        e=Events(ix,t,db.sid[ix],np.full(len(t),90.),t-8,np.full(len(t),30.),t)
        out,y=labels(db,e)
        price,gap=distance(db,e)
        db.x[ix,32]=np.linspace(.02,.05,len(t))
        y0=(t%13<5).astype(float)
        a=simple(db,e,out,PRIMARY,y0,price,gap)
        y0[t+10>=600]=1.
        b=simple(db,e,out,PRIMARY,y0,price,gap)
        np.testing.assert_array_equal(a[t<700],b[t<700])
        self.assertTrue(np.isfinite(a[t>=300]).all())
        self.assertFalse(np.allclose(a[t>700],b[t>700]))
