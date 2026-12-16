import unittest
import numpy as np
from .identity import normalize, audit_rows
from .robust import similar, trimmed_industry, settings
from .signals import leadership, inverse, retests
from .test_signals import launch


class Robustness(unittest.TestCase):
    def test_match(self):
        a=(1,b'010101')
        b=(1,b'020202')
        fake={a:'(주) SAMPLE 보통주',b:'new'}
        book={'010101':['sample','x'],'020202':['old','y']}
        arr=audit_rows(('20200102',{},[a,b],np.zeros((2,50)),None),fake,book,{})
        np.testing.assert_array_equal(arr[:,2],[1,0])
        self.assertEqual(normalize('법인보통주식회사'), '법인보통')

    def test_trim(self):
        x=np.tile(np.arange(5),3)
        y=np.arange(15.)
        q=trimmed_industry(np.zeros(15),y,x>1)
        self.assertTrue((q[:,2]==14).all())
        self.assertEqual(q[-1,3],8/14)
        self.assertGreater(q[0,1],q[13,1])

    def test_similar(self):
        rng=np.random.default_rng(88)
        data=np.exp(rng.normal(size=(31,121))*.003)
        ret=np.zeros(31)
        ret[0]=1
        stats=similar(data,ret,ret>0)
        self.assertEqual(stats[0,1],0)
        self.assertTrue((stats[:,1]<=.10).all())

    def test_link(self):
        db=launch()
        rev=inverse(db)
        tr=leadership(db)
        pat=retests(db,tr,rev)
        sector=np.zeros(db.n)
        blank=np.zeros(db.n,bool)
        out=settings(db,tr,rev,pat,sector,sector,{'peers':(blank,blank)})
        self.assertFalse(out['core'].any())
