from types import SimpleNamespace
import unittest
import numpy as np
from .test_account import fixture,bar
from .mechanism import daily,outcomes


class MechanismChecks(unittest.TestCase):
    def test_holdoutcome_ignores_stop_and_early_high(self):
        table = SimpleNamespace(y=np.array([-.1]),indices=np.array([0]))
        db = fixture({1:bar(100,91),2:bar(86,136),20:bar(137,138)})
        db.days = len(db.t)
        v = outcomes(db,table)
        self.assertLess(v['fixed8'][0],-.13)
        self.assertGreater(v['noExit'][0],.37)
        self.assertEqual(v['touch30'][0],1.)
        db.tape[18,0]=0
        self.assertTrue(all(np.isnan(y[0]) for y in outcomes(db,table).values()))

    def test_gap_direction(self):
        z = np.arange(10)
        q = daily(z,np.where(z>7,-.08,.04),False)
        np.testing.assert_allclose(q,[1,0,100,4,-8])
        self.assertTupleEqual(tuple(daily(z,(z>=8)*1.,True)[:3]),(1.,0.,100.))
