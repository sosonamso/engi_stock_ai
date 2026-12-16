from unittest import TestCase
from unittest.mock import patch
import numpy as np
from .test_calendar import demo
from . import market as m
from .universe import is_last


class Rotating(TestCase):
    def setUp(self):
        self.db=db=demo(24,2020)
        self.u=u=m.cohort(db)
        x=1.+db.x[:,44]*0
        x[:]=np.arange(len(x))%24
        db.base=x
        self.bank={'day':x[u.e.ix], 'week':-x[u.e.ix], 'mom':np.sin(x[u.e.ix])}

    def test_trade(self):
        db=self.db
        q=m.queues(db,self.u,self.bank)
        a,b=db.span(2020,2024)
        for group in m.SAMPLES:
            z=m.account(db,q['day'],(a,b),group,m.TESTS['strict'])
            names={}
            for r in z.trades:
                if group!='all':self.assertEqual(is_last(db.dates[r.day-1]),group=='last')
                self.assertEqual(r.end,min(r.day+19,b))
                names[r.day]=names.get(r.day,0)+1
            self.assertLessEqual(max(names.values()),10 if group=='last' else 3)
            self.assertTrue(m.info(db,z)['names']<=10)

    def test_cross(self):
        bounds=self.db.span(2020,2024)
        with patch.object(m,'emit') as log:
            m.diagnostics(self.db,self.u,self.bank,'last','x',bounds)
            rows=[r.kwargs for r in log.call_args_list if r.args[0]=='mxTransfer']
            self.assertAlmostEqual(rows[0]['ic'],-rows[1]['ic'])
            self.assertGreater(rows[0]['dates'],40)

    def test_training(self):
        e=self.u.e
        self.assertTrue((self.u.cal.weekday[e.t]==4).all())
        self.assertTrue(self.u.last[self.u.eligible].all())
        self.assertTrue((e.t[self.u.eligible]+60<self.db.days).all())
        self.assertEqual(m.inputs(self.db,self.u,'daily').shape,(len(e),40,8))
