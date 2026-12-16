import datetime
import unittest
import numpy as np
from ..rebuild.book import replay
from ..rebuild.settlement import reconcile
from .risk import alternatives, STRESS, details, attribute, tail_stats
from .test_signals import panel


def queue():
    db = panel(130,10)
    db.dates = [(datetime.date(2022,1,1)+datetime.timedelta(i)).strftime('%Y%m%d')
                for i in range(db.days)]
    top = [v.tolist() for v in db.lut]
    db.x[:,32] = np.tile(np.arange(10)*.005+.01, db.days)
    lead = np.zeros(db.n,bool)
    lead[db.lut[:,8]] = True
    db.x[db.lut[1:,9],32] = .02
    return db,top,lead


class Tail(unittest.TestCase):
    def test_wait(self):
        db,top,tt = queue()
        s,hot = alternatives(db,top,tt)
        self.assertEqual(len(hot),2*db.days)
        self.assertEqual(s['trim'].cap(8),.05)
        self.assertEqual(s['trim'].cap(7),.10)
        self.assertIn(8,s['leader'].orders[0])
        self.assertNotIn(9,s['leader'].orders[0])
        self.assertIn(59,s['low'].orders[5])
        self.assertNotIn(59,s['wait'].orders[5])
        self.assertIn(69,s['wait'].orders[6])

    def test_account(self):
        db,top,tt = queue()
        s,hot = alternatives(db,top,tt)
        for rule in STRESS.values():
            books = {k:replay(db,v,(0,129),rule) for k,v in s.items()}
            for k,r in books.items():
                reconcile(db,r,rule)
                stats = details(r)
                self.assertEqual(stats['deep'],stats['cuts'][2])
                z = attribute(db,books['B'],r,hot)
                self.assertAlmostEqual(z['difference'],r.nav[-1]-books['B'].nav[-1],places=4)
            vals = list(tail_stats(books,20,200))
            self.assertEqual(len(vals),len(books)-1)
            self.assertEqual(vals[0]['difference'].shape,(6,))
