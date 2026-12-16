import unittest
from unittest.mock import patch
import numpy as np
from .test_calendar import demo,sample
from .cup import Cups
from . import confirmation as c
from ..data import O,H,L,C,RAW,VOL


class Confirm(unittest.TestCase):
    def setUp(self):
        self.db=db=demo(5,620)
        e=sample(db)
        self.e=e=e.subset(slice(0,5))
        self.day=t=e.t[0]
        e.peak[:]=100
        self.c=Cups(e,dict(dry=e.sid==0,strict=e.sid<1),dict(handle=np.full(5,.08)))
        p=self.tape=db.tape.reshape(-1,5,7)
        for k in [C,O,RAW,H,L]:p[t:t+30,:,k]=99
        p[t:t+30,:,H]=99.5
        p[t:t+30,:,L]=98
        p[:,:,VOL]=100
        p[t+1,:4,H]=128
        p[t+1,:3,C]=101
        p[t+1,0,VOL]=150
        p[t+2,1,[O,RAW,C,H,L]]=[103,103,103,103,101]
        p[t+2,2,[O,RAW,C,H,L]]=[106,106,106,106,104]

    def test_confirm(self):
        d,x=c.cases(self.db,self.c)
        self.assertEqual(d['pivot'].fill.tolist(),[True]*4+[False])
        self.assertEqual(d['nextOpen'].fill.tolist(),[True,True,False,True,False])
        self.assertEqual(d['close'].fill.tolist(),[True,True,False,False,False])
        self.assertEqual(d['burst'].fill.tolist(),[True]+[False]*4)
        self.assertEqual(d['ceiling'].fill.tolist(),[True,False,False,True,False])
        self.assertTrue(d['pivot'].hit[0])
        self.assertFalse(d['nextOpen'].hit.any())
        self.assertEqual(d['close'].end[0],self.day+21)
        self.assertTrue(d['nextOpen'].net[0]<0)
        self.assertLess(d['raise50'].net[3],d['pivot'].net[3]+.000001)

    def test_no_lookahead(self):
        d,x=c.cases(self.db,self.c)
        q=c.flags(self.db,self.c)
        self.tape[self.day+2:,:,H]*=2
        self.tape[self.day+2:,:,VOL]*=2
        z,y=c.cases(self.db,self.c)
        np.testing.assert_array_equal(x['entry'][:4],y['entry'][:4])
        np.testing.assert_array_equal(d['burst'].fill[:4],z['burst'].fill[:4])
        self.assertTrue(z['close'].hit[0])
        for k,v in c.flags(self.db,self.c).items():np.testing.assert_array_equal(v,q[k])

    def test_matched_and_scaled(self):
        e=sample(self.db)
        e.peak[:]=self.db.tape[self.db.lut[e.t,e.sid],C]*1.01
        raw=Cups(e,dict(strict=e.sid==2,dry=e.sid>0),
                 dict(handle=np.full(len(e),.06),close=np.full(len(e),.99)))
        strict=raw.cut(raw.mask['strict'])
        self.db.span=lambda *args:(260,619)
        with patch.object(c,'PERIODS',dict(test=(2018,2019))),patch.object(c,'emit') as out:
            c.groupcheck(self.db,strict)
            c.matched(self.db,c.leadership(self.db),raw,strict)
        def get(key,**sel):
            rows=[x.kwargs for x in out.call_args_list if x.args[0]==key
                  and all(x.kwargs[k]==v for k,v in sel.items())]
            self.assertEqual(len(rows),1)
            return rows[0]
        a,b=[get('mxConfirm',mode=k,group='all') for k in ('pivot','fast')]
        w=get('mxConfirmGap',block=60,mode='pivot',control='fast')
        self.assertAlmostEqual(a['scaled'],a['ev']*4/7)
        self.assertAlmostEqual(w['diff'],a['orderEV']*4/7-b['orderEV'])
        self.assertIn('joint',get('mxConfirmGap',block=60,mode='pivot',control='neighbors'))
