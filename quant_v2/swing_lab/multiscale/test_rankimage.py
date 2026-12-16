from unittest import TestCase
from unittest.mock import patch
import numpy as np
from .test_calendar import demo,sample
from . import rankimage as r


class Placebo(TestCase):
    def test_labels(self):
        db=demo(5,640)
        e=sample(db)
        y=np.column_stack([e.sid,e.t])
        mask=e.sid!=3
        q=r.shuffled(e,y,mask)
        self.assertTrue((q!=y).any())
        np.testing.assert_array_equal(q[:,1],y[:,1])
        np.testing.assert_array_equal(q[~mask],y[~mask])
        np.testing.assert_array_equal(q.reshape(-1,5,2).sum(1),y.reshape(-1,5,2).sum(1))

    def test_issuer(self):
        x=np.tile(np.arange(10),50)
        a=r.sums_by_name(x,x*.5)
        self.assertEqual(a['maxRepeat'],50)
        self.assertEqual(a['exTop'],1.)
        self.assertLess(np.linalg.norm(r.neutral(x,x[:,None])),1e-4)

    def test_groups(self):
        db=demo(70,900)
        c=r.calendar(db.dates)
        e=r.frame(db,r.leadership(db))
        paths,active,y=r.prepare(db,e)
        u=r.Frames(e,np.ones(len(e),bool),paths,y,active,c)
        table={k:db.sid[e.ix]+i for i,k in enumerate(['dayImage','scramble','low'])}
        with patch.object(r,'emit') as log:
            r.metrics(db,u,table,'test',(260,899))
            rec=[q.kwargs for q in log.call_args_list if q.args[0]=='mxBands']
            self.assertEqual(len(rec),8)
            self.assertEqual(len(rec[0]['values']),len(r.BANDS))
