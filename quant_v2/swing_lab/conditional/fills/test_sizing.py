import unittest
import numpy as np
from ...data import FEE
from ..test_orders import candle
from ..ledger import Order,simulate
from .test_execution import trial
from .execution import plan,rise,source
from .sizing import stagger,price_grid


class Staged(unittest.TestCase):
    def setUp(self):self.d,self.top=trial()

    def check(self,first=.5,part=1.,qty=11):
        a=plan(self.d,self.top,'regular')
        s=stagger(a,rise(a),first,part)
        return Order(s,0,0,qty,s.y.start.reserve[0]*qty,1).activate(self.d,1)

    def test_two(self):
        p=self.check()
        self.assertEqual(p.qty,11)
        self.assertAlmostEqual(p.raw,(10010*5+10120*6)/11.)
        self.assertAlmostEqual(p.cost,(10010*5+10120*6)*(1+FEE))
        self.assertTrue(p.late)
        p=self.check(part=.5)
        self.assertEqual(p.qty,8)
        self.assertAlmostEqual(p.raw,(10010*5+10120*3)/8.)

    def test_unsigned(self):
        candle(self.d,1,10510,10700,9000,10400)
        self.assertIsNone(self.check())
        candle(self.d,1,10400,10700,9000,10400)
        self.assertEqual(self.check().qty,5)
        candle(self.d,1,9350,10100,9200,9400)
        self.assertEqual(self.check().qty,11)
        candle(self.d,1,9360,10090,9200,9400)
        self.assertIsNone(self.check(qty=1))
        self.assertEqual(self.check().qty,5)

    def test_same_purchase(self):
        a=plan(self.d,self.top,'regular')
        s=source(a,rise(a))
        r=stagger(a,rise(a),0.)
        def sim(q):return simulate(self.d,[q],(0,30)).nav
        np.testing.assert_allclose(sim(s),sim(r),rtol=0,atol=.01)
        for tag,n,x in price_grid(a):
            z=x.y.start
            self.assertTrue(np.all(z.raw<=z.cap))
            self.assertEqual(len(x.queue[0]),3)
