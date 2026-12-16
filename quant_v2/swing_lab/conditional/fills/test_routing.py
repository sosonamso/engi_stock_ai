import unittest
import numpy as np
from ..test_orders import candle
from ..ledger import simulate
from .execution import plan
from .test_execution import trial
from .routing import next_open,mixed


class Late(unittest.TestCase):
    def setUp(self):self.db,self.top=trial()
    def spec(self,mode):return next_open(plan(self.db,self.top,'regular'),mode)
    def test_delay(self):
        candle(self.db,1,10000,10600,9800,10110)
        candle(self.db,2,10200,10400,9950,10000)
        s=self.spec('held')
        self.assertTrue(s.y.start.fill[0])
        self.assertEqual(s.y.start.day[0],2)
        o=simulate(self.db,[s],(0,2),slots=1)
        self.assertEqual(o.trades[0].day,2)
        self.assertAlmostEqual(o.exposure[1],0.)
        self.assertGreater(o.committed[1],0.)
        self.assertFalse(self.spec('fail').y.start.fill[0])
        candle(self.db,2,10510,10600,9900,10000)
        self.assertFalse(self.spec('held').y.start.fill[0])

    def test_failed(self):
        candle(self.db,1,9800,10100,9200,9600)
        self.assertTrue(self.spec('fail').y.start.fill[0])
        s=self.spec('held').y.start
        self.assertEqual(s.closed[0],1)
        self.assertFalse(s.fill[0])
        candle(self.db,1,9800,10090,9200,9600)
        self.assertFalse(self.spec('fail').y.start.fill[0])
        self.assertTrue(self.spec('any').y.start.fill[0])

    def test_hybrid(self):
        a=plan(self.db,self.top,'regular')
        for x,y in [('rank3','reverse3'),('thinOpen','thickOpen')]:
            np.testing.assert_array_equal(mixed(a,x),~mixed(a,y))
        with self.assertRaises(ValueError):mixed(a,'bad')
