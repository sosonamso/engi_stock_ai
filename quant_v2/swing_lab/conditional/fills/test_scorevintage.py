import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from .test_score_tape import history
from .scorevintage import bounds,version,names


class TestVersion(unittest.TestCase):
    def test_strict_outcome(self):
        self.assertEqual(bounds('rolling',2024,1),('20210101','20240101','20240101','20250101'))
        self.assertEqual(bounds('quarter',2025,4),('20160101','20250401','20250401','20250701'))
        self.assertEqual(bounds('quarter',2025,10)[-1],'20260101')
        self.assertEqual(bounds('fixed',2024,1)[1],'20190101')
        self.assertEqual(bounds('replica',2021,1)[0],'20160101')
        self.assertEqual(bounds('replica',2022,1)[0],'20190101')
        with self.assertRaises(ValueError):bounds('grow',2024,7)

    def test_membership(self):
        d,m,p=history(n=10,m=100)
        d.allowed[1]=True
        p[0,:20]=91
        i=np.arange(d.n)
        v=SimpleNamespace(i=i,db=d,t=d.t,mon=m,f=SimpleNamespace(only=np.ones(d.n,bool)),liquid=m.points>90)
        q=names(v,{'replica':m.points})
        self.assertEqual(q['replica'].sum(),20)
        self.assertEqual(q['rank10'].sum(),90)
        self.assertEqual(q['top5'].sum(),45)
        self.assertEqual(q['liquid'].sum(),900)
        self.assertFalse(any(t[d.t==1].any() for t in q.values()))

    def test_outcome_cutoff_invariance(self):
        d,m,p=history(n=8,m=100)
        d.dates=[str(y)+'0104' for y in range(2019,2027)]
        d.year=np.arange(2019,2027)
        d.base=np.tile(np.arange(100),8)
        history_rows=[('2017%04d'%u,'2018%04d'%u,1,np.arange(100),np.full(100,.04)) for u in range(101,170)]
        changes=[('20181214','20190102',1,np.arange(100),-np.ones(100))]*100
        with patch('swing_lab.conditional.fills.scorevintage.emit'):
            v=version(d,m,history_rows+changes,'grow')
            baseline=version(d,m,history_rows,'grow')
            control=version(d,m,history_rows+changes,'fixed')
        np.testing.assert_equal(v[:100],baseline[:100])
        np.testing.assert_equal(control,baseline)
        self.assertTrue(np.any(v[100:]!=control[100:]))
