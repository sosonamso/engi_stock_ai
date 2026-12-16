import unittest
import numpy as np
from .evidence import episodes,projection


class Evidence(unittest.TestCase):
    def test_clusters(self):
        x = episodes(np.array([5,5,6,31,51,75]),np.array([1,1,0,0,1,0]),
                     np.array([.08,.08,-.04,-.04,.08,-.04]))
        self.assertEqual((x['dates'],x['oneDate'],x['largest'],x['clusters']),(5,2,3,3))
        self.assertEqual(x['bestWithout'][0],3)
        self.assertAlmostEqual(x['bestWithout'][1],100/3.)

    def test_midrank_auc(self):
        y = np.array([1,1,0,0,1,0,0])
        p = np.array([3,1,1,0,2,0,1])
        a,w = projection(y,p)
        self.assertAlmostEqual(a,11/12)
        self.assertAlmostEqual(w.mean(),0.)
