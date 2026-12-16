import unittest
import numpy as np
from .test_calendar import demo,sample
from . import ink as a


class Separation(unittest.TestCase):
    def setUp(self):
        db=demo(3,500)
        ids=sample(db).ix[:50]
        self.x=a.bars(db,a.calendar(db.dates),ids)[0]

    def picture(self,mode,x=None):
        x=self.x if x is None else x
        return a.channel(x,a.raster(x),mode)

    def test_independent(self):
        new=self.x.copy()
        new[:,:,:2]=new[:,:,1::-1]
        for k in ('plain','onlyVolume'):
            np.testing.assert_array_equal(self.picture(k),self.picture(k,new))
        for k in ('signed','onlyDirection'):
            self.assertFalse(np.array_equal(self.picture(k),self.picture(k,new)))
        vol=self.x.copy()
        vol[:,:10,4]*=10
        for k in ('line','smooth','onlyDirection'):
            np.testing.assert_array_equal(self.picture(k),self.picture(k,vol))
        self.assertFalse(np.array_equal(self.picture('onlyVolume'),self.picture('onlyVolume',vol)))

    def test_smooth(self):
        c=self.x[:,:,1]
        s=np.column_stack([c[:,max(0,i-4):i+1].mean(1) for i in range(c.shape[1])])
        np.testing.assert_array_equal(a.lines(s,1),self.picture('smooth'))
        for k in ('line','smooth'):
            y=self.picture(k)
            self.assertFalse(y[:,32:].any())
            self.assertFalse(y[:,:,:,1].any())
            self.assertTrue((y[:,:32,:,0].max(1)==3).all())
            self.assertEqual(y.max(),3)

    def test_original_panel(self):
        x=self.x
        base=a.raster(x)
        untouched=base.copy()
        for k in a.MODES:a.channel(x,base,k)
        np.testing.assert_array_equal(base,untouched)
        base[:,:32]=0
        np.testing.assert_array_equal(base,self.picture('signed'))
        self.assertTrue((self.picture('onlyVolume')[:,:,:,1]==0).all())
        with self.assertRaises(ValueError):self.picture('missing')
