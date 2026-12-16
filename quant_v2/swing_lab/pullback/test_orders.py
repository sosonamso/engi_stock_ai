from dataclasses import replace
import unittest
from .test_events import quotes,one
from ..data import O,C,H,L,RAW
from .orders import LIMIT,TRIGGER
from .outcomes import play,TIME,STOP,HIT


class DayOrders(unittest.TestCase):
    def test_bid_and_sequence(self):
        db,e = quotes(),one()
        db.tape[71,H] = 115
        self.assertFalse(play(db,e,LIMIT).fill[0])
        db.tape[71,L] = 97
        self.assertEqual(play(db,e,LIMIT).reason[0],TIME)
        high = replace(LIMIT,favorable_entry=True)
        self.assertEqual(play(db,e,high).reason[0],HIT)
        db.tape[71,C] = 113
        self.assertEqual(play(db,e,LIMIT).reason[0],HIT)
        db.tape[71,L] = 92
        self.assertEqual(play(db,e,LIMIT).reason[0],STOP)

    def test_trigger(self):
        db,e = quotes(),one()
        self.assertFalse(play(db,e,TRIGGER).fill[0])
        db.tape[71,[O,RAW,L,H]] = [95,95,94,108]
        self.assertEqual(play(db,e,TRIGGER).reason[0],STOP)
        upper = replace(TRIGGER,favorable_entry=True)
        self.assertEqual(play(db,e,upper).reason[0],TIME)
        db.tape[71,H] = 115
        self.assertTrue(play(db,e,upper).hit[0])
        db.tape[71,[O,RAW]] = 106
        self.assertFalse(play(db,e,upper).fill[0])
