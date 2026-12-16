import unittest
from unittest.mock import patch
import numpy as np
from .test_calendar import demo
from .cupvalue import common,static,run
from .cup import scan,take
from .bars import calendar


class Economics(unittest.TestCase):
    def test_uniform(self):
        tr=np.arange(15,30000)
        j=common(tr,2024)
        self.assertEqual(len(np.unique(j)),20000)
        np.testing.assert_array_equal(j,common(tr,2024))
        self.assertTrue(np.isin(j,tr).all())
        self.assertNotEqual(j.tolist(),common(tr,2023).tolist())

    def test_inputs(self):
        db=demo(4,1000)
        for confirm in (False,True):
            frame=take(scan(db,db.t>260,calendar(db.dates),confirm=confirm))
            risk,geo=static(db,frame)
            self.assertEqual(geo.shape,(len(frame.e),15))
            self.assertEqual(risk.shape,(len(frame.e),11))
            self.assertTrue(np.isfinite(geo).all())
            self.assertEqual(frame.mask['all'].sum(),len(frame.e))
