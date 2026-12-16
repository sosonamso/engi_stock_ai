import unittest
import numpy as np
from .test_features import sample
from .features import features
from .orders import execute
from .outcome import play
from .breadth import market,unique,REC,ATOPEN
from .ledger import feed,simulate


class Broad(unittest.TestCase):
    def test_rank(self):
        d=sample(570,30)
        f=features(d)
        f.active[:]=True
        flag=d.sid<3
        v=market(d,f,flag)
        self.assertEqual(v.n[510],30)
        self.assertEqual(v.k[510],3)
        self.assertEqual(v.rate[510],.10)
        self.assertAlmostEqual(v.other[510],2/29)
        self.assertTrue(v.top[510])
        flag[d.t>510]=False
        u=market(d,f,flag)
        for k in vars(v):
            np.testing.assert_array_equal(getattr(v,k)[:511],getattr(u,k)[:511])
    def test_overlap(self):
        d=sample(330,3)
        ix=np.flatnonzero((d.t>252)&(d.t<310))
        y=play(d,execute(d,ix,ATOPEN),REC)
        keep=unique(y,np.ones(len(ix),bool))
        a=simulate(d,[feed(d,y,flat=.004)],(250,325),participation=0,auction_sizing=True)
        self.assertEqual(set(v.ix for v in a.trades),set(ix[keep]))
        self.assertEqual(len(a.trades),keep.sum())
