import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from .test_events import quotes,one
from .events import Events
from .outcomes import play, PRIMARY
from .book import simulate, instructions, DipLot
from .report import STRESS
from ..data import O,C,H,L,RAW


class Verification(unittest.TestCase):
    def test_portfolio(self):
        db,e = quotes(),one()
        db.dates = [str(x).replace('-','') for x in np.arange('2023-01-01','2023-04-12',dtype='datetime64[D]')]
        db.x[:,44] = np.log(1.e10)
        db.stops = np.zeros(len(db.t))+.07
        db.tape[77,H] = 110.
        picks = instructions(db,e,[True],[.3])
        b = [[] for _ in db.t]
        b[70] = [70]
        for policy,reason,n in [('dip','target',1),('last','time',0),('first','target',1)]:
            r,stats = simulate(db,(0,100),b,e,picks,policy,checks=play(db,e))
            self.assertEqual(stats['pulls'],n)
            self.assertEqual(len(r.trades),1)
            self.assertEqual(r.trades[0].reason,reason)
            self.assertLessEqual(r.trades[0].cost,1.e7)
            self.assertAlmostEqual(r.nav[-1]-1.e8,r.trades[0].proceeds-r.trades[0].cost)

    def test_random_paths(self):
        # Vector code for every label vs a separate bar-by-bar cash implementation.
        n,d = 384,26
        rng = np.random.default_rng(912)
        lut = np.arange(d*n).reshape(d,n)
        tape = np.ones((d,n,7))
        c = 100*np.exp(rng.normal(0,.041,(d,n)).cumsum(0))
        o = np.vstack([c[:1],c[:-1]])*np.exp(rng.normal(0,.018,(d,n)))
        tape[:,:,C] = c
        tape[:,:,O] = tape[:,:,RAW] = o
        tape[:,:,L] = np.minimum(o,c)*(1.-rng.uniform(0,.04,(d,n)))
        tape[:,:,H] = np.maximum(o,c)*(1.+rng.uniform(0,.04,(d,n)))
        tape[4:,:20,0] = 2
        tape[2,20:47,O:L+1] = c[1,20:47,None]*.7
        db = SimpleNamespace(days=d,sid=np.arange(n),lut=lut,tape=tape.reshape(-1,7),
                             year=np.full(d,2024),tax=np.full(d,.0018))
        t = np.zeros(n,int)
        e = Events(np.arange(n),t,np.arange(n),c[0]*1.08,t-2,c[0]*.85,t)
        for rule in (PRIMARY,*STRESS.values()):
            r = play(db,e,rule)
            for i in np.flatnonzero(r.fill):
                day = rule.lag
                lot = DipLot(db,i,day,tape[day,i],10,rule,e.peak[i])
                for f in range(day,d):
                    tr = lot.update(f,False)
                    if tr is not None:
                        break
                self.assertEqual(r.end[i],tr.end)
                self.assertAlmostEqual(tr.pnl,r.net[i],places=8)
