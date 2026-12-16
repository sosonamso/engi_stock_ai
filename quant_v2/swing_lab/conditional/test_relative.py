import json
from unittest.mock import patch
import unittest
import numpy as np
from .test_orders import stub
from .benchmarks import index_moves, parse_price, parse_theme
from .relative import group_strength


class Relative(unittest.TestCase):
    def test_no_self(self):
        r=np.array([.24,0.,-.01,.01,.01])
        ids=np.zeros(5,int)
        valid,strong,leading=group_strength(np.arange(5),ids,r,np.ones(5))
        self.assertTrue(valid.all())
        self.assertFalse(strong[0])
        self.assertFalse(leading.any())
    def test_dedup(self):
        r=np.array([.04,.05,.02,.02,.02])
        members=np.tile(np.arange(5),2)
        ids=np.repeat([1,2],5)
        _,_,lead=group_strength(members,ids,r,np.array([5,2,1,1,1]))
        np.testing.assert_equal(lead,[True,False,False,False,False])
    def test_market(self):
        d=stub()
        def series(j):
            return [[t,100+i,100+i+j,100+i-j,100+i] for i,t in enumerate(d.dates)]
        m=series(1)
        q=series(2)
        m[21][2]+=1000
        with patch('pathlib.Path.read_text',return_value=json.dumps(dict(KOSPI=m,KOSDAQ=q))):
            a=index_moves(d)
        np.testing.assert_allclose(a[21,0,:2],[.5,2.5])
        np.testing.assert_allclose(a[21,1,:2],[.25,1.25])
        self.assertLess(a[22,0,0],.02)
    def test_bad_ref(self):
        with self.assertRaises(ValueError):parse_price(b'<html></html>','KOSPI')
        with self.assertRaises(ValueError):parse_theme(b'','20260501')
