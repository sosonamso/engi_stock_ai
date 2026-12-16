import unittest
from unittest.mock import patch
import numpy as np
from .test_paired import mock
from .challenge import switches,permutation,turnover,carry,placebo
from .releases import WIDTH
from ..rebuild.book import Strategy,replay,TESTS


class Challenge(unittest.TestCase):
    def test_strata(self):
        v=np.arange(40).reshape(20,2)
        c=np.arange(20)<10
        no=permutation(v,c,c,100)
        self.assertEqual(no['movable'],0)
        np.testing.assert_array_equal(no['asGood'],[100,100])
        yes=permutation(v,c,np.zeros(len(v)),100)
        self.assertEqual(yes['movable'],10)
        self.assertFalse(permutation(v,~(c|~c),c))

    def test_masks(self):
        x=np.full((4,2,WIDTH),np.nan)
        x[:3,0]=[101,8089,1,.25,.02,10,0,np.nan,.08,.10,np.nan]
        x[1,0,6]=-5.
        x[2,0,6]=2.
        x[1,0,1]=8088
        f=switches(x,np.full(len(x),105))
        np.testing.assert_array_equal(f['back'],[1,1,0,0])
        np.testing.assert_array_equal(f['neg'],[0,1,0,0])
        np.testing.assert_array_equal(f['quarter'],[1,0,0,0])

    def test_run(self):
        db,_,g,top,e=mock()
        x=np.tile(np.array([101,8089,1,.25,.02,10,-1,np.nan,.08,.10,np.nan]),(db.n,2,1))
        valid=np.ones(len(e),bool)
        spans=dict.fromkeys(('test','since','pre','pool'),(0,129))
        with patch('swing_lab.lead.challenge.emit'):
            turnover(db,e,valid,g,x,np.full(db.days,104),spans)
            carry(db,spans,e,{'main':valid},np.ones(len(e)),top,top)
            placebo(db,top,g==1,(0,129),replay(db,Strategy(top),(0,129),TESTS['strict']),'test',5)
