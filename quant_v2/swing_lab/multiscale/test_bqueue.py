import unittest
from unittest.mock import patch
import numpy as np
from ..data import SEG,RAW,O,H,C,L
from ..rebuild.book import Strategy,TESTS,replay
from ..stages import low_atr
from .walk import Score
from .test_calendar import demo
from .bars import calendar
from .bqueue import snapshot,outcomes,reorder,usable,reconcile,accounts


class BQueue(unittest.TestCase):
    def setUp(self):
        self.db=db=demo(10,630)
        self.top=top=[db.lut[t].tolist() if t>=261 else [] for t in range(db.days)]
        self.e=snapshot(db,top)
        self.span=(261,625)

    def test_update(self):
        db,e=self.db,self.e
        net,code,y=outcomes(db,e)
        r=replay(db,Strategy(self.top),self.span,TESTS['strict'])
        self.assertGreater(reconcile(r,e,net),80)
        self.assertTrue(np.isnan(net[e.t+20>=db.days]).all())
        self.assertTrue((code[e.t+20>=db.days]=='short').all())
        np.testing.assert_array_equal(y[:,1],(net<=-.08))
        i=261
        k=db.lut[i+1,0]
        bar=db.tape[db.lut[i,0],C]
        db.tape[k,[RAW,O,H,L,C]]=bar*np.array([1.06,1.06,1.20,1.00,1.09])
        net,code,_=outcomes(db,e)
        self.assertEqual(code[0],'miss')
        self.assertTrue(np.isnan(net[0]))

    def test_order(self):
        db,e=self.db,self.e
        day=261
        cal=calendar(db.dates)
        self.assertTrue(usable(db,e,cal).all())
        low=low_atr(db,self.top)
        q=np.tile(np.arange(9,-1,-1,dtype=float),len(e)//10)
        res=reorder(self.top,e,q,low,'trim')
        self.assertEqual(res[day],self.top[day][2:])
        db.tape[db.lut[day-81,0],SEG]=2
        u=usable(db,e,cal)
        self.assertFalse(u[0])
        self.assertTrue(u[1])
        res=reorder(self.top,e.subset(u),q[u],low,'trim')
        self.assertEqual(res[day],low[day])
        q[0]=np.nan
        self.assertEqual(reorder(self.top,e,q,self.top,'rerank')[day],self.top[day])

    def test_export(self):
        db,e=self.db,self.e
        rng=np.random.default_rng(50)
        net,code,y=outcomes(db,e)
        raw={k:rng.random(len(e)) for k in ('day','week','blend','images','tab','hybrid')}
        fc={k:Score(x,x,x>.9) for k,x in raw.items()}
        bank={k:fc for k in ('profit','deep','target','loss')}
        from . import bqueue
        db.span=lambda a,b:self.span
        with patch.object(bqueue,'SPANS',dict(test=(2018,2019))), \
             patch.object(bqueue,'contrast'), patch.object(bqueue,'emit') as log:
            accounts(db,self.top,bank,e,e,net,code,np.ones(len(e),bool))
            self.assertGreater(log.call_count,50)
