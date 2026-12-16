import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch
from .test_calendar import demo
from . import universe as u
from ..data import SEG,O,C


class LastFriday(unittest.TestCase):
    def test_dates(self):
        self.assertTrue(u.is_last('20241227'))
        self.assertFalse(u.is_last('20241226'))
        self.assertFalse(u.is_last('20241220'))
        self.assertTrue(u.is_last('20241129'))

    def test_hold(self):
        db=demo(5,730)
        e=u.frame(db,SimpleNamespace(valid=db.t>=261))
        t=e.t[0]
        db.tape[db.lut[t+1,0],SEG]=0
        db.tape[db.lut[t+3,1],SEG]=0
        db.tape[db.lut[t+6,2],SEG]=0
        db.tape[db.lut[t+1,3],O]=db.tape[db.lut[t,3],C]*1.06
        p,keep,y=u.prepare(db,e)
        for d,(a,b,c,k) in p.items():
            self.assertFalse(a[0])
            self.assertTrue(a[1])
            self.assertTrue(k[1])
            self.assertEqual(c[1],-1.)
            self.assertEqual(k[2],d>5)
            self.assertFalse(a[3])
            self.assertEqual(b[3],0.)
            self.assertTrue(a[4])

    def test_metrics(self):
        db=demo(32,730)
        e=u.frame(db,SimpleNamespace(valid=db.t>=261))
        p,keep,y=u.prepare(db,e)
        a=np.column_stack([p[i][1] for i in u.HORIZONS])
        with patch.object(u,'emit') as log:
            u.summarise(db,e,{'day':a,'wrong':-a},y,p,'demo',(261,729),0)
            out=[r.kwargs for r in log.call_args_list if r.args[0]=='mxIC']
            self.assertAlmostEqual(out[0]['ic'],1.)
            self.assertAlmostEqual(out[1]['ic'],-1.)
            self.assertAlmostEqual(out[0]['auc'],1.)
            self.assertAlmostEqual(out[1]['auc'],0.)
