import unittest
import numpy as np
from ..test_orders import candle
from ..ledger import simulate
from .execution import plan,source,rise
from .test_execution import trial
from .protect import entry_plans


class Protection(unittest.TestCase):
    def setUp(self):
        self.db,self.top=trial()

    def run_one(self,day,rule):
        a=plan(self.db,self.top,'regular')
        v=entry_plans(a)[day][rule]
        return simulate(self.db,[v],(0,25),slots=1).trades[0]

    def test_failed(self):
        candle(self.db,1,9990,10500,9880,10050)
        candle(self.db,2,10700,11000,9800,10010)
        for leg in ('touch','B'):
            f=self.run_one(leg,'first')
            self.assertEqual((f.reason,f.end),('failed',2))
            self.assertGreater(f.pnl,.04)
            f=self.run_one(leg,'prior')
            self.assertEqual((f.reason,f.end),('time',20))

    def test_recover(self):
        candle(self.db,1,10000,10600,9990,10110)
        f=self.run_one('touch','third')
        self.assertEqual(f.end,4)
        self.assertEqual(self.run_one('touch','short').end,5)
        self.assertEqual(self.run_one('touch','ten').end,10)

    def test_block(self):
        candle(self.db,1,9600,10500,8800,9000)
        self.assertEqual(self.run_one('touch','first').reason,'stop')
        candle(self.db,1,9600,11800,8700,9000)
        candle(self.db,2,9200,11800,8900,10500)
        self.assertEqual(self.run_one('touch','first').reason,'stop')
        self.assertEqual(self.run_one('B','first').reason,'target')

    def test_same(self):
        a=plan(self.db,self.top,'regular')
        table=entry_plans(a)
        for k,s in [('B',a.opening),('touch',source(a,rise(a)))]:
            def nav(v):return simulate(self.db,[v],(0,25)).nav
            np.testing.assert_array_equal(nav(s),nav(table[k]['standard']))
