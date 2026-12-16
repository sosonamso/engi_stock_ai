import unittest
import numpy as np
from ..data import H,L,C
from .test_events import quotes,one
from .outcomes import play
from .orders import LIMIT
from .book import instructions,simulate
from .bid import opportunity


class BidBook(unittest.TestCase):
    def test_late_price_auction_and_missed_slot(self):
        db,e = quotes(),one()
        db.dates = [str(x).replace('-','') for x in np.arange('2023-01-01','2023-04-12',dtype='datetime64[D]')]
        db.x[:,44] = np.log(1.e10)
        picks = instructions(db,e,[True],[.32])
        top = [[] for _ in db.t]
        span = (0,100)
        def path():
            out = play(db,e,LIMIT)
            return simulate(db,span,top,e,picks,'dip',LIMIT,out)[0]
        prior = play(db,e)
        miss = play(db,e,LIMIT)
        r = path()
        self.assertEqual((r.offered,len(r.trades)),(1,0))
        self.assertEqual(opportunity(e,prior,miss,np.ones(1,bool),span)['openonly'],1)
        db.tape[71,[H,L]] = [112.,97.]
        r = path()
        self.assertEqual((r.late,r.trades[0].reason),(1,'time'))
        self.assertAlmostEqual(r.trades[0].cost/r.trades[0].qty,98.*1.001*1.00015)
        db.tape[71,C] = 111.
        self.assertEqual(path().trades[0].reason,'target')
        db.tape[71,L] = 92.
        self.assertEqual(path().trades[0].reason,'stop')
