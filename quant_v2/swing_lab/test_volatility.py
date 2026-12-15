from types import SimpleNamespace
import unittest
import numpy as np
from .volatility import policy,partition


class VolatilityChecks(unittest.TestCase):
    def test_known_before_fill_and_split_by_risk(self):
        db = SimpleNamespace(n=12,x=np.zeros((12,50)))
        db.x[1:11,32] = [1,5,3,7,6,10,9,8,4,2]
        high = partition(db,[[],list(range(1,11))])
        self.assertEqual(np.flatnonzero(high).tolist(),[6,7])
        rule,unit = policy(high,'halfSize30')
        self.assertEqual((rule(1).levels[0][0],rule(6).levels[0][0]),(1.15,1.3))
        self.assertEqual((unit(1),unit(7)),(.10,.05))
        self.assertEqual(policy(high,'low10')[0](1).levels[0][0],1.1)
        self.assertEqual(policy(high,'highSplit')[0](6).levels[0][1],.5)
