import unittest
from types import SimpleNamespace
import numpy as np
from .downside import keep,within


class DownsideTests(unittest.TestCase):
    def test_veto_preserves_b_order_and_uses_no_outcome(self):
        risk = np.array([3,7,5,10,8,1,4,6,9,2.])
        t = SimpleNamespace(t=np.repeat([0,2],10),indices=np.arange(20))
        result = keep(t,np.r_[risk,np.full(10,np.nan)],3)
        self.assertEqual(result,[[0,1,2,4,5,6,7,9],[],[]])
        y = np.where(risk>8,-.08,.04)
        np.testing.assert_allclose(within(y,risk,risk),[1,0,100,4,-8,100,8])
        y[0]=np.nan
        self.assertFalse(np.isfinite(within(y,risk,risk)).any())
