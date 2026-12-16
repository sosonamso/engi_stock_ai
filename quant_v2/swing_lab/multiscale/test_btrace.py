from unittest import TestCase
from unittest.mock import patch
import numpy as np
from .test_calendar import demo,sample
from . import btrace as a


class Risk(TestCase):
    def test_similar(self):
        t=np.repeat(np.arange(80),3)
        atr=np.tile([.03,.033,.05],80)
        y=atr==.03
        with patch.object(a,'emit') as log:
            a.matched(t,atr,y,{'OK':y*1.,'tied':y*0.},(0,80),'test')
            for rec in log.call_args_list:
                r=rec.kwargs
                self.assertEqual(r['n'],80)
                self.assertEqual(r['auc'],dict(atr=0.,OK=1.,tied=.5)[r['mode']])

    def test_future(self):
        db=demo(3,2450)
        e=sample(db)
        x=np.column_stack([e.sid,e.t%17])
        y=e.sid==2
        ok=np.ones(len(y),bool)
        z=a.combine(db,e,x,ok,y)
        y[db.year[e.t]>=2024]^=True
        res=a.combine(db,e,x,ok,y)
        q=db.year[e.t]==2024
        self.assertGreater(q.sum(),100)
        np.testing.assert_allclose(z.p[q],res.p[q])
        self.assertTrue(np.isfinite(z.p[q]).all())

    def test_ledger(self):
        db=demo(6,2410)
        top=[list(db.lut[t]) if t>=260 and t%6==0 else [] for t in range(db.days)]
        e=a.snapshot(db,top)
        net,_,_=a.outcomes(db,e)
        rng=np.random.default_rng(11)
        tab={k:rng.random(len(net)) for k in ['atr','week']}
        f={k:a.Score(v,v,v>.9) for k,v in tab.items()}
        with patch.object(a,'SPANS',dict(test=(2024,2026))),patch.object(a,'emit') as log, \
             patch.object(a,'contrast'):
            a.audit(db,top,e,net,f)
            cases=[r.kwargs for r in log.call_args_list if r.args[0]=='mxStarts']
            self.assertEqual(len(cases),5)
            self.assertGreater(min(r['n'] for r in cases),20)
