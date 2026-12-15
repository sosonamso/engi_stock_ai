import unittest
import numpy as np

from .validation import circular_sum,compare_returns,matched_pools,draw_names
from .test_specialist import sample


class TestValidation(unittest.TestCase):
    def test_circular_sum(self):
        x=np.random.default_rng(451).normal(0,1,(29,4))
        rng=np.random.default_rng(29)
        for block in (1,7,15,29):
            rng=np.random.default_rng(29)
            expected=[]
            for _ in range(10):
                k=rng.integers(0,len(x),(len(x)+block-1)//block)
                j=(k[:,None]+np.arange(block)).ravel()[:len(x)]%len(x)
                expected.append(x[j].sum(0))
            np.testing.assert_allclose(circular_sum(x,block,10,29),expected,atol=1.e-11)

    def test_same_path(self):
        x=np.random.default_rng(44).normal(.0004,.01,1200)
        data=compare_returns(np.column_stack((x,x,x+.0004)),5,20,200)
        self.assertEqual(data[0]['low'],0.)
        self.assertEqual(data[0]['high'],0.)
        self.assertAlmostEqual(data[1]['diff'],100*np.exp(x.sum()/5)*np.expm1(.0004*1200/5))
        self.assertTrue(data[1]['low']>0.)

    def test_matched_pool_unique_and_no_outcomes(self):
        db=sample()
        rows=[[] if i%3 else list(range(88*i,88*i+10)) for i in range(db.days)]
        pools,dist=matched_pools(db,rows)
        self.assertTrue(dist>0.)
        db.net*=-1
        a=draw_names(pools,np.random.default_rng(117))
        b=draw_names(matched_pools(db,rows)[0],np.random.default_rng(117))
        self.assertEqual(a,b)
        for t,(original,control) in enumerate(zip(rows,a)):
            self.assertFalse(set(original)&set(control))
            self.assertEqual(len(set(control)),len(original))
            self.assertTrue(all(int(db.t[i])==t for i in control))
