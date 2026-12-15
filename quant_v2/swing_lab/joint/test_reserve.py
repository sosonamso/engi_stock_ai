import unittest
from types import SimpleNamespace
import numpy as np
from ..rebuild.book import TESTS,Strategy,replay
from .reserve import replay_cap,recipes,occupancy,no_recent


def sample():
    days = 72
    symbols = 20
    t = np.arange(days)
    px = np.zeros((1+days*symbols,7))
    px[1:] = [1,10000,10000,10200,9800,10000,1.e5]
    lookup = np.arange(1,1+days*symbols).reshape(days,symbols)
    stamps = [str(d).replace('-','') for d in np.busday_offset('2022-01-03',t)]
    x = np.zeros((days*symbols,50))
    x[:,44] = np.log1p(3.e9)
    db = SimpleNamespace(sid=np.tile(np.arange(symbols),days), t=np.repeat(t,symbols),
        tape=px,lut=lookup,dates=stamps,tax=np.full(days,.002),x=x,stops=np.full(len(x),.06))
    top = [list(range(i*symbols+10*(i%2),i*symbols+10*(i%2)+10)) for i in t]
    low = [s[:8] for s in top]
    both = t==1
    return db, top, low, both


class TestReserve(unittest.TestCase):
    def test_first_after_twenty_quiet_sessions(self):
        mask = np.zeros(100,bool)
        mask[[0,20,21,42,50,71]] = True
        self.assertEqual(np.flatnonzero(no_recent(mask)).tolist(),[0,42,71])

    def test_actual_opportunity_and_no_forced_exit(self):
        db,top,low,both = sample()
        plans = recipes(top,low,both)
        for k,n,first,more in [('reserve',10,8,2),('B',10,10,0),('cap8',8,8,0)]:
            for test in ('std','strict'):
                r = replay_cap(db,plans[k],(0,15),test)
                info = occupancy(db,r,plans[k],low,both)['all']
                self.assertEqual((info['held'],info['count']),(first,more))
                self.assertEqual(len(r.trades),n)
                self.assertTrue(all(tr.end==15 for tr in r.trades))
                self.assertLessEqual(max(u.cost for u in r.trades),1.e7)

    def test_full_capacity_is_reference_under_stress(self):
        db,top,low,both = sample()
        db.tape[db.lut[3,0],2] = 8800
        db.tape[db.lut[4,0],1] = 9000
        db.tape[db.lut[5,7],3] = 11550
        db.lut[10,1] = 0
        db.tape[db.lut[1,6],1:6] = [11100,11000,11200,10900,11100]
        for k in ('B','switch'):
            p = recipes(top,low,both)[k]
            for test in ('std','strict','hard','cost','lag','mature'):
                a = replay_cap(db,p,(0,69),test)
                b = replay(db,Strategy(p.rows),(0,69),TESTS[test])
                np.testing.assert_allclose(a.nav,b.nav,atol=1.e-6,rtol=0)
                self.assertEqual([(u.ix,u.day,u.end,u.qty) for u in a.trades],
                                 [(u.ix,u.day,u.end,u.qty) for u in b.trades])

    def test_prior_only_capacity(self):
        db,top,low,both = sample()
        p = recipes(top,low,both)['reserve']
        x = replay_cap(db,p,(0,69),'strict')
        both[40:] = True
        y = replay_cap(db,recipes(top,low,both)['reserve'],(0,69),'strict')
        np.testing.assert_equal(x.nav[:42],y.nav[:42])
        top[1] = []
        with self.assertRaises(ValueError):recipes(top,low,both)
