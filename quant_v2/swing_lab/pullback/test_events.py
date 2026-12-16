import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from .events import patterns, find, confirm, features, Events
from .outcomes import play, PRIMARY, STOP, HIT, TIME, BROKEN
from .metrics import auc, describe
from ..data import O, C, H, L, RAW


def quotes(n=101):
    days = np.arange(n)
    tape = np.array([[1.,100.,100.,101.,99.,100.,1200.]]*n)
    return SimpleNamespace(n=n, days=n, t=days, ptr=np.arange(n+1), sid=days*0, lut=days[:,None],
                           tape=tape, x=np.zeros((n,50)), z=np.zeros((n,50)),
                           breadth=np.ones((n,2))*.5, year=days*0+2023, tax=days*0.+.002,
                           sl=lambda t: slice(t,t+1))


def one():
    a = np.array([70])
    return Events(a, a, a*0, a*0.+106, a-3, a*0.+80, a)


class Formation(unittest.TestCase):
    def test_formation(self):
        x = np.ones((6,31))*100
        x[:, -3:] = (120,117,114)
        x[1, -1] = 117
        x[2, -2] = 102
        x[3, -3] = 119.
        x[4, -8] = 124.
        x[5, -2] = 121.
        ok, age, peak, base = patterns(x)
        np.testing.assert_array_equal(ok,[1,0,0,0,0,0])
        self.assertEqual((age[0],peak[0],base[0]),(2,120,100))

    def test_causal(self):
        db = quotes()
        db.tape[67:75,C] = [125,122,118,116,115,116,118,117]
        db.tape[67:75,H] = db.tape[67:75,C]+1
        db.tape[67:75,L] = db.tape[67:75,C]-1
        e = find(db)
        self.assertEqual(e.t.tolist(), [69])
        self.assertEqual(confirm(db,e).t.tolist(), [73])
        x, seq = features(db,e)
        db.tape[70:76,C] = 400
        e2 = find(db).subset(np.array([0]))
        self.assertEqual(e2.t.tolist(), [69])
        x2, seq2 = features(db,e2)
        np.testing.assert_array_equal(x,x2)
        np.testing.assert_array_equal(seq,seq2)

    def test_ordering(self):
        db, e = quotes(), one()
        db.tape[71,[H,L]] = [110,95]
        v = play(db,e)
        self.assertTrue(v.tie[0] and v.reason[0] == STOP)
        self.assertAlmostEqual(v.net[0],.96*.999*(1-.00215)/(1.001*1.00015)-1.)
        self.assertTrue(play(db,e,replace(PRIMARY,best_order=True)).hit[0])
        db.tape[71,[H,L]] = [105,98]
        db.tape[72,[O,H,L]] = [109,111,93]
        self.assertTrue(play(db,e).hit[0])
        db.tape[72,O] = 94
        v = play(db,e)
        self.assertTrue(v.gap[0] and v.reason[0]==STOP and v.net[0] < -.06)

    def test_fill_maturity_lock(self):
        db, e = quotes(), one()
        v = play(db,e)
        self.assertEqual(v.reason[0],TIME)
        self.assertEqual(describe(v,v.fill)['hit'],0)
        self.assertFalse(play(quotes(80),e).mature[0])
        db.tape[71,[O,RAW]] = 104
        self.assertFalse(play(db,e).fill[0])
        db.tape[71,[O,RAW]] = 100
        db.tape[72,O:L+1] = 70
        db.tape[73,O] = 68
        v = play(db,e)
        self.assertTrue(v.lock[0] and v.end[0]==73 and v.net[0] < -.32)
        db.tape[72,0] = 2
        v = play(db,e)
        self.assertTrue(v.reason[0]==BROKEN and v.end[0]==80)
        self.assertAlmostEqual(auc(np.array([1,0,1,0]),np.array([.5,.5,.7,.2])),.875)

    def test_predefined_support_never_changes_fill(self):
        db,e = quotes(),one()
        db.tape[71,L] = 97.
        a = play(db,e,support=np.array([99.]))
        b = play(db,e,support=np.array([94.]))
        self.assertTrue(a.fill[0] and b.fill[0])
        self.assertEqual((a.reason[0],b.reason[0]),(STOP,TIME))
        self.assertAlmostEqual(a.net[0],.98*.999*(1-.00215)/(1.001*1.00015)-1.)

    def test_reclaim_and_close(self):
        db, e = quotes(), one()
        e = replace(e, peak=np.array([112.]))
        db.tape[71,[H,L,C]] = [110,95,98]
        self.assertFalse(play(db,e).hit[0])
        self.assertFalse(play(db,e,replace(PRIMARY,close_stop=True)).hit[0])
        db.tape[72,H] = 113.
        self.assertTrue(play(db,e,replace(PRIMARY,close_stop=True)).hit[0])
        db.tape[71,C] = 96
        self.assertEqual(play(db,e,replace(PRIMARY,close_stop=True)).reason[0],STOP)
