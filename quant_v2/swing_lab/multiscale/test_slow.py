from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from .test_calendar import demo,sample
from .cup import Cups
from . import slowpivot as s


class Decompose(TestCase):
    def setUp(self):
        self.db=db=demo(7,600)
        self.tr=SimpleNamespace(score=db.x[:,1])
        e=sample(db)
        e.peak[:]=db.tape[db.lut[e.t,e.sid],2]*1.02
        self.raw=Cups(e,dict(strict=e.sid==3),dict(handle=np.full(len(e),.06),close=np.full(len(e),.98)))
        self.strict=self.raw.cut(e.sid==3)
        self.db.span=lambda *args:(261,599)

    def test_pairs(self):
        v,d=s.neighbors(self.db,self.tr,self.raw,self.strict)
        self.assertEqual(len(v),len(self.strict.e))
        self.assertTrue((self.raw.e.sid[v[:,0]]==3).all())
        self.assertTrue((self.raw.e.sid[v[:,1:]]!=3).all())
        with patch.object(s,'PERIODS',dict(test=(2018,2019))),patch.object(s,'emit') as mock:
            s.linked(self.db,self.tr,self.raw,self.strict)
            self.assertEqual(mock.call_count,6)

    def test_factors(self):
        with patch.object(s,'PERIODS',dict(test=(2018,2019))),patch.object(s,'emit') as mock:
            s.grid(self.db,self.strict)
            records=[v.kwargs for v in mock.call_args_list if v.args[0]=='mxFactor']
            values=[v.kwargs['ev'] for v in mock.call_args_list if v.args[0]=='mxCell']
            self.assertEqual(len(records),2)
            p=records[0]['delta']
            self.assertEqual(len(p),10)
            self.assertAlmostEqual(p[6],values[-1]-values[0])
            self.assertAlmostEqual(p[-3],np.mean(values[4:])-np.mean(values[:4]))

    def test_ledgers(self):
        top=[self.db.lut[t,:3].tolist() for t in range(self.db.days)]
        with patch.object(s,'SPANS',dict(test=(2018,2019))),patch.object(s,'emit') as mock, \
             patch.object(s,'prepare',return_value=top),patch('swing_lab.multiscale.bqueue.emit'):
            s.portfolios(self.db,self.tr,self.strict)
            self.assertEqual(len([v for v in mock.call_args_list if v.args[0]=='mxLedger']),15)
