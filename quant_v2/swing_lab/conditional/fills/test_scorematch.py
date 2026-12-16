import unittest
from types import SimpleNamespace
import numpy as np
from .liquid_placebo import Frame
from .scorematch import other_match


class Neighbors(unittest.TestCase):
    def setUp(self):
        r=[SimpleNamespace(k=j,j=j) for j in range(10)]
        self.s=np.zeros(6,int)
        self.x=np.zeros((10,4))
        self.x[:,0]=np.arange(10)*.1
        self.x[:,1]=np.arange(10)[::-1]*.1
        self.x[:,2]=np.arange(10)
        self.x[1:3,2]=[20,19]
        p=tuple(np.arange(8) for _ in range(4))
        self.r=Frame((),tuple(r[8:]),tuple(r[:8]),(p,p),
                     (np.arange(8)[::-1],np.arange(8)[::-1]))

    def get(self,k):
        return [q.k for q in other_match(self.r,k,self.x,self.s)]

    def test_ranks(self):
        self.assertEqual(self.get('nearest1'),[7,6])
        self.assertEqual(self.get('nearest2'),[6,5])
        self.assertEqual(self.get('nearest5'),[3,2])
        self.assertEqual(self.s[4],0)

    def test_short_pool_fallback(self):
        self.r.pools=((np.array([1]),np.arange(8)),)*2
        self.assertEqual(self.get('nearest2'),[1,6])
        self.assertEqual(self.s[4],1)
        self.assertEqual(self.s[0],1)
        self.assertEqual(self.s[1],1)

    def test_weak_unconditioned(self):
        self.assertEqual(self.get('weak5'),[0,1])
        self.assertEqual(self.get('weak20'),[9,8])
        self.assertEqual(self.get('allAmount')[:2],[1,2])
        self.assertEqual(len(self.get('allWeak20')),10)
        self.assertEqual(self.get('priceAmount'),[7,6])
