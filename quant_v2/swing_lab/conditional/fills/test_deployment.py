import unittest
from types import SimpleNamespace
import numpy as np
from .deployment import capacity,rotate,restart_days,outcomes,summary


class Deployment(unittest.TestCase):
    def test_reservation(self):
        self.assertAlmostEqual(capacity(5)*3.e9,1973684.2105263)
        self.assertEqual(capacity(0),.005)
        with self.assertRaises(ValueError):capacity(3)
        q=[[1,2],[],[2,3],[4,5],[9,8,7]]
        self.assertEqual(rotate(q),[[1,2],[],[3,2],[4,5],[9,8,7]])
        self.assertEqual(q[2],[2,3])

    def test_starts(self):
        db=SimpleNamespace(dates=['20260110','20260111','20260204','20260205','20260319'])
        self.assertEqual(restart_days(db,1,4),[1,2,4])
        nav=[100,100,120,90,500]
        a,b=outcomes(nav,2)
        self.assertAlmostEqual(a,-10)
        self.assertAlmostEqual(b,-25)
        with self.assertRaises(ValueError):outcomes(nav,5)

    def test_paired(self):
        a=np.array([[101,-10],[2,-11],[-21,-22]],float)
        b=np.array([[70,-30],[4,-5],[-30,-15]],float)
        d=summary(a,b)
        self.assertEqual([d[k] for k in ('n','higher','safer','both','loss20','dd20')],[3,2,1,1,1,1])
