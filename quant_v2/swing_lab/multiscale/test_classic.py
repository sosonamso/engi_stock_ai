from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from .test_calendar import demo,sample
from .cup import Cups
from .classic import filters
from . import detector as d


class Carts(TestCase):
    def test_rally(self):
        g=dict(prior=np.array([.6,.60,.6,.60]),bottom=np.full(4,85.),rim=np.full(4,100.),
               handle=np.array([.049,.055,.05,.05]),right=np.array([10,10,19,21]),
               depth=np.array([.16,.17,.12,.20]))
        mask={k:np.ones(4,bool) for k in ('strict','dry','burst')}
        tr=SimpleNamespace(trend=np.ones(4,bool))
        c=Cups(SimpleNamespace(ix=np.arange(4)),mask,g)
        m=filters(tr,c)
        np.testing.assert_array_equal(m['standard'],[1,0,1,0])
        np.testing.assert_array_equal(m['third'],[0,0,1,0])
        np.testing.assert_array_equal(m['half'],[1,0,1,0])

    def test_ledger(self):
        db=demo(6,640)
        e=sample(db)
        db.span=lambda a,b:(261,639)
        e.peak[:]=db.tape[db.lut[e.t,e.sid],2]*1.02
        c=Cups(e,dict(strict=e.sid==5,all=np.ones(len(e),bool)),dict(handle=np.full(len(e),.06)))
        tr=SimpleNamespace(score=db.x[:,1])
        rows=[db.lut[t,:3].tolist() for t in range(db.days)]
        z={'rule':c.mask['strict'],'weekly':e.sid>=3}
        with patch.object(d,'TASKS',dict(test=(2018,2019))),patch.object(d,'emit') as log, \
             patch.object(d,'prepare',return_value=rows),patch.object(d,'contrast'):
            d.check(db,tr,c,z)
            self.assertEqual(len([v for v in log.call_args_list if v.args[0]=='mxLedger']),10)
