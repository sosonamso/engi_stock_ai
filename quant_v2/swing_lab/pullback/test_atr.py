import unittest
from types import SimpleNamespace
import numpy as np
from .atr import plans


class Budget(unittest.TestCase):
    def test_equal_size_and_no_order_change(self):
        stops = np.arange(4,14)*.01
        db = SimpleNamespace(x=np.tile(stops[:,None],(1,50)),stops=stops)
        row = [5,4,6,3,8,1,7,9,2,0]
        s = plans(db,[[],row])
        self.assertEqual(s['low'].orders[1],[i for i in row if i<8])
        self.assertEqual(s['budget'].orders,[[],row])
        self.assertAlmostEqual(sum(map(s['budget'].cap,row)),sum(map(s['equal'].cap,row)))
        self.assertTrue(all(s['budget'].cap(i)*stops[i]<=.0050001 for i in row))
        self.assertEqual(s['trim'].cap(9),.05)
