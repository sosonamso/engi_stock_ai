import unittest
from dataclasses import dataclass
import numpy as np
from .pulse import terms,effects,select,past


class Sources(unittest.TestCase):
    def test_prior(self):
        y=np.array([.9,.7,.1,.0])
        np.testing.assert_allclose(past(y,2),[.5,.9,.8,.4])
        np.testing.assert_allclose(past(y,1),[.5,.9,.7,.1])
        @dataclass
        class S:
            queue:list
        s=S([list(range(10))]*4)
        q=select(s,np.arange(4),past(y,1),'count')
        self.assertEqual(list(map(len,q.queue)),[5,9,7,1])
        self.assertEqual(s.queue[-1],list(range(10)))

    def test_additive(self):
        hit=np.array([[1]*10,[0]*10],bool)
        y=np.tile([.05,-.05],(10,1)).T
        g=terms(y,y*hit,hit).sum(0)
        np.testing.assert_allclose(effects(g),[50,0,2.5,0,0,2.5,0,2.5],atol=1.e-9)
        z=hit.T.reshape(2,10)
        t=y.T.reshape(2,10)
        q=terms(t,(t-.01)*z,z).sum(0)
        expected=[50,0,2.,-.5,2.5,0,0,2.]
        np.testing.assert_allclose(effects(q),expected,atol=1.e-9)
        np.testing.assert_allclose(effects(np.vstack([q,g]))[:,0],expected,atol=1.e-9)
        with self.assertRaises(ValueError):terms(t,t,z)
