import unittest
import numpy as np
from ..ledger import original
from ..test_orders import stub,candle
from .namepool import source,instructions,construct,sample,check,reference,play


class Pool(unittest.TestCase):
    def test_pick(self):
        x=np.tile(np.arange(12),(330,10,1))
        a=sample(x,np.random.default_rng(100))
        np.testing.assert_equal(a,sample(x,np.random.default_rng(100)))
        self.assertTrue(np.all(np.diff(np.sort(a,axis=1),axis=1)>0))
        self.assertGreater(len(set(a[:,0])),8)
        with self.assertRaises(ValueError):sample(x[:,:,:9],np.random.default_rng(1))

    def test_count(self):
        b=[10,-20,50,100,50,75,5]
        group=np.array([b,[20,-30,55,104,60,70,3],[4,-15,60,110,50,65,2]])
        r=reference(b,group)
        self.assertEqual(r['both'],1)
        self.assertEqual(r['values']['dd']['tiedOrHigher'],2)
        self.assertEqual(r['values']['cagr']['band'][1],10.)

    def test_budget(self):
        n,m=78,32
        db=stub(n,m)
        db.stops=np.full(db.n,.08)
        db.x[:,44]=np.log1p(6e9)
        db.x[:,32]=np.arange(n*m)%m*.001+.03
        for t in [2,11,34]:
            candle(db,t,10000,12000,10000,10300,31)
            candle(db,t,8000,8300,7900,8000,30)
        days=np.arange(n-1)
        grid=np.arange(m)[None,:]+days[:,None]*m
        lookup=instructions(db,days,grid,n-1)
        order=grid[:,-10:]
        signal=source(db,days,order)
        empty=original(db,[[]]*n,tag='rsi')
        book=construct(db,days,order,lookup,n-1)
        self.assertEqual([x.cap for x in book[0][-1]],[.1]*8+[.05]*2)
        for first in (0,10):
            x=play(book,first)
            self.assertLess(check(db,signal,empty,(first,n-1),x),.01)
