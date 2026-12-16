from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from . import pivotnet as p
from .test_calendar import demo,sample
from .cup import Cups
from .walk import Score


class Waiting(TestCase):
    def test_bounded(self):
        z=SimpleNamespace(net=np.array([-.4,-.30,0,.15,.30,.50,np.nan]),hit=np.zeros(7,bool))
        x=p.targets(z)
        np.testing.assert_allclose(x[:,3],[0.,0.,.5,.75,1.,1.,.5])
        np.testing.assert_array_equal(x[:,1],[1,1,0,0,0,0,0])
        np.testing.assert_array_equal(x[:,2],[0,0,0,1,1,1,0])

    def test_slow_book(self):
        db=demo(5,600)
        e=sample(db)
        db.span=lambda x,y:(261,599)
        e.peak[:]=db.tape[db.lut[e.t,e.sid],2]*1.02
        c=Cups(e,dict(strict=e.sid==4,all=np.ones(len(e),bool)),dict(handle=np.full(len(e),.06)))
        tr=SimpleNamespace(score=db.x[:,1])
        rows=[db.lut[t,:2].tolist() for t in range(db.days)]
        li=p.trigger(db,c)
        sims={k:p.paths(db,e,li,r,c.mask['all']) for k,r in [('base',p.SLOW),('hard',p.HARD)]}
        v=np.linspace(.001,.999,len(e))
        tab={k:Score(v,v,v>.6) for k in ('geometry','tab','blend','images','joint','multi')}
        bank={'hit':tab,'ev':tab}
        with patch.object(p,'SPANS',dict(test=(2018,2019))),patch.object(p,'emit') as log, \
             patch.object(p,'prepare',return_value=rows),patch.object(p,'contrast'):
            p.accounts(db,tr,c,li,bank,sims)
            self.assertEqual(log.call_count,54)
            record=log.call_args_list[2].kwargs
            self.assertEqual(record['pulls'],record['n'])
            self.assertEqual(record['checked'],16)
            self.assertLessEqual(record['checked'],(sims['base'][0].fill&c.mask['strict']).sum())
