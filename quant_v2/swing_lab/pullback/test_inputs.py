import unittest
import numpy as np
from types import SimpleNamespace
from .inputs import visible,paired,same_day,decisions


class Inputs(unittest.TestCase):
    def test_channel_masks_do_not_leak(self):
        x = np.ones((5,103),'f4')
        seq = np.ones((5,40,8),'f4')
        for k,width,channels in [('complete',103,8),('candle',0,7),
                                 ('rank50',50,0),('numbers',103,0),('mixed',50,7)]:
            a,b = visible(x,seq,k)
            self.assertTrue(np.all(a[:,:width]==1))
            self.assertTrue(np.all(a[:,width:]==0))
            self.assertTrue(np.all(b[:,:,:channels]==1))
            self.assertTrue(np.all(b[:,:,channels:]==0))
        self.assertTrue(x.all() and seq.all())
        with self.assertRaises(ValueError):
            visible(x[:,:50],seq,'candle')

    def test_date_weight_and_ties(self):
        scores = np.array([0.,1.,3.,3.,3.,1.,2.])
        data = same_day(np.array([0,0,2,2,2,3,3]),
                        np.array([0,1,1,0,1,1,1]),scores,(0,3))
        np.testing.assert_allclose(data,[1.,np.nan,.5,np.nan])
        with self.assertRaises(ValueError):
            same_day(np.array([2,1]),np.array([1,0]),np.array([4.,5.]),(0,2))

    def test_paired_constant_effects(self):
        t = np.repeat(np.arange(85),2)
        y = np.arange(len(t))%2
        x = np.column_stack((y,y,1-y))
        p,d,c,n = paired(t,(0,84),x,y)
        self.assertEqual(n,85)
        np.testing.assert_allclose(p[:,0],[1.,0.,1.])
        np.testing.assert_allclose(d[:,2],[1.,-1.,1.])
        for z in c:
            np.testing.assert_allclose(z[:,2,1],[1.,-1.,1.])
            np.testing.assert_allclose(z[:,1],0.)

    def test_selections_ignore_future(self):
        t = np.arange(900)
        db = SimpleNamespace(year=2018+t//100,span=lambda a,b:((a-2018)*100,(b-2017)*100-1))
        raw = np.random.default_rng(200).random((900,4))
        e = SimpleNamespace(t=t)
        before = decisions(db,e,raw,raw)
        raw[500:] = 1.-raw[500:]
        after = decisions(db,e,raw,raw)
        for k in before:
            np.testing.assert_array_equal(before[k][:500],after[k][:500])
        self.assertTrue((before['both']==(before['avoid'] & before['q90'])).all())
