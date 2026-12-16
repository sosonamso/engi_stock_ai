import unittest
from unittest.mock import patch
import numpy as np
from dataclasses import replace
from ..pullback.outcomes import PRIMARY, play
from .test_tickets import fixture,bar
from .overlay import schedule,reserve,matched,calendar_stress,ledger


class Seat(unittest.TestCase):
    def test_reserved(self):
        db,e,_=fixture()
        top=[[] for _ in db.dates]
        top[18]=db.lut[18,1:].tolist()+[db.lut[18,0]]
        picks=[[] for _ in db.dates]
        picks[18]=[0]
        for side in (True,False):
            r,attrs=reserve(db,(0,129),top,e,picks,PRIMARY,play(db,e),side)
            self.assertEqual(attrs['pulls'],int(side))
            self.assertEqual(r.offered,9+int(side))
            self.assertEqual(len(r.trades),r.offered)
            self.assertGreaterEqual(r.nav.min(),9.e7)
            self.assertEqual(calendar_stress(db,r,r)['relative'],0.)
        with patch('swing_lab.lead.overlay.emit'):
            ledger(db,(0,129),'test',dict.fromkeys(('B','low','bothOrder'),top),
                   e,picks,'base',PRIMARY,play(db,e))

    def test_gap_coincidence(self):
        db,e,_=fixture()
        top=[[] for _ in db.dates]
        picks=[[] for _ in db.dates]
        picks[18]=[0]
        bar(db,19,104.,105.,107.,104.)
        main,extra,fills=schedule(db,(0,129),top,e,picks,PRIMARY)
        self.assertFalse(fills)
        self.assertEqual(extra[18],[0])
        top[18]=[e.ix[0]]
        main,extra,fills=schedule(db,(0,129),top,e,picks,PRIMARY)
        self.assertEqual(extra[18],[])
        self.assertFalse(fills[e.ix[0]][3])
        with self.assertRaises(ValueError):
            schedule(db,(0,129),top,e,picks,replace(PRIMARY,order='limit'))

    def test_no_backfill(self):
        db,e,_=fixture()
        picks=[[] for _ in db.dates]
        top=[[] for _ in db.dates]
        top[18]=db.lut[18,:].tolist()
        bar(db,19,106.,106.,107.,106.)
        m,_,fills=schedule(db,(0,129),top,e,picks,PRIMARY)
        self.assertEqual(len(m[18]),9)
        self.assertEqual(len(fills),8)
        self.assertNotIn(db.lut[18,-1],fills)

    def test_orders(self):
        db,e,_=fixture()
        bar(db,19,102.,100.,103.,99.)
        ref=play(db,e)
        out=play(db,e,replace(PRIMARY,cap=0.))
        ss=matched(e,ref,out,np.array([True]),(0,129))
        self.assertEqual(ss['missed'],1)
        self.assertAlmostEqual(ss['orderDelta'],-100*ref.net[0])
