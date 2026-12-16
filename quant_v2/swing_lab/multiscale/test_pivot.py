import unittest
from unittest.mock import patch
import numpy as np
from ..lead.tickets import paths
from ..data import O,C,L,H,RAW
from ..pullback.outcomes import play
from .test_calendar import demo,sample
from .cup import Cups
from .cuptrades import cases,trigger,paired,audit


class Pivot(unittest.TestCase):
    def setUp(self):
        self.db=db=demo()
        self.e=e=sample(db)
        e.peak[:]=db.tape[db.lut[e.t,e.sid],C]*1.01
        self.all=np.ones(len(e),bool)
        self.c=Cups(e,{k:self.all for k in ('strict','quiet','strong','elite','peer','active')},
                    dict(handle=np.full(len(e),.07)))

    def test_frozen_signal(self):
        e,c,db=self.e,self.c,self.db
        p=trigger(db,c)
        j=e.t[0]
        tape=db.tape.reshape(-1,4,7)
        _,_,opts=next(cases())
        x=p.price[0]
        tape[j+1,0,[O,RAW,C,H,L]]=x*np.array([.995,.995,1.,1.012,.953])
        self.assertEqual(trigger(db,c).price[0],x)
        tape[j+1,1,[O,RAW,C,H,L]]=p.price[1]*np.array([1.03,1.03,1.04,1.06,.96])
        res,meta=paths(db,e,p,opts['pivot'],np.arange(len(e))<2)
        self.assertTrue(res.fill[0])
        self.assertTrue(meta['unsure'][0])
        self.assertLess(res.net[0],-.04)
        self.assertEqual(meta['reason'][1],'gap')

    def test_pair(self):
        _,u,opts=next(cases())
        db,e=self.db,self.e
        ref=play(db,e,u)
        alt,_=paths(db,e,trigger(db,self.c),opts['pivot'],self.all)
        r=paired(e,(300,850),self.all,14,dict(open=ref,test=alt,same=ref),reps=150)
        self.assertEqual(len(r),6)
        self.assertAlmostEqual(r[2]['delta'],0.)
        keep=(e.t>=300)&(e.t<=836)
        self.assertAlmostEqual(r[1]['mean'],100*np.nan_to_num(alt.net[keep]).mean())
        self.assertEqual(r[1]['orders'],keep.sum())

    def test_audit(self):
        self.c=self.c.cut(slice(0,140))
        with patch('swing_lab.multiscale.cuptrades.PERIODS',dict(prior=(2018,2019))), \
             patch('swing_lab.multiscale.cuptrades.emit') as mock:
            audit(self.db,self.c,'day')
            self.assertGreater(mock.call_count,30)
