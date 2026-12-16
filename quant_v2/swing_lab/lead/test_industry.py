import unittest
from pathlib import Path
import tempfile
import numpy as np
from .reference import join_row, previous
from .industry import peers, partition, limit_rows, flow, history
from .test_signals import panel


class Industry(unittest.TestCase):
    def test_reference(self):
        values = {'20250304':10,'20250310150100':20}
        self.assertEqual(previous('20250310',values,True),10)
        self.assertEqual(previous('20250310',values),20)
        self.assertEqual(previous('20250303',values),{})
        group = {}
        key = (1,b'000000')
        book = {'000000':['First Name','sector']}
        earn = {'000000':[.2,.03,'2026']}
        self.assertEqual(join_row(key,'FirstName',book,earn,group),(0,.2,.03))
        bad = join_row(key,'renamed',book,earn,group)
        self.assertTrue(bad[0]==-1 and np.isnan(bad[1]))

    def test_exclusion(self):
        g = np.array([0]*5+[1]*4+[-1]*6)
        w = np.zeros(len(g))
        w[:2] = 1
        p = peers(g,w,w>0)
        self.assertTrue(np.isnan(p[5:]).all())
        self.assertEqual(p[0,1],.25)
        self.assertEqual(p[2,1],.50)
        self.assertLess(p[0,0],p[3,0])
        self.assertEqual(limit_rows([list(range(len(g)))],g)[0],[0,1,5,6,9,10,11,12,13,14])

    def test_early_vintage(self):
        db = panel(3,5)
        db.year[:] = (2017,2018,2019)
        sector = np.repeat([-1,7,7],5)
        db.x[:,20] = 1.
        a = history(db,sector)
        self.assertTrue(np.isnan(a[:5]).all())
        self.assertTrue(np.isfinite(a[5:]).all())
        np.testing.assert_array_equal(a[5:,1],np.ones(10))

    def test_partition(self):
        z=np.array([1,1,0],bool)
        v=partition({'all':np.array([1,1,1],bool)},{'x':(z,np.array([1,0,0],bool))})
        self.assertEqual(set(v),{'xYes','xNo','xNA'})
        np.testing.assert_array_equal(sum(v.values()),np.ones(3))

    def test_delay(self):
        with tempfile.TemporaryDirectory() as path:
            db = panel(d=9,n=2)
            db.root=Path(path)
            db.dates=list(map(str,range(9)))
            a=np.array([[t,s,10,1,1,1] for t in range(9) for s in range(2)
                        if (t,s)!=(3,1)])
            a[(a[:,0]==6)&(a[:,1]==0),3] = -10
            np.save(db.root/'flow.npy',a)
            from unittest.mock import patch
            with patch('swing_lab.lead.industry.emit'):
                f=flow(db)
            self.assertEqual(f[12],1.)
            self.assertEqual(f[14],0.)
            self.assertTrue(np.isnan(f[13]))
