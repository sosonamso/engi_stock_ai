from dataclasses import replace
import unittest
import numpy as np
from .signals import leadership, retests, inverse
from .test_signals import launch
from .context import aligned, special, context, before
from ..data import C, H, L, VOL
from ..pullback.walk import labels
from ..pullback.model import learn, scores


class Inputs(unittest.TestCase):
    def test_no_future(self):
        db = launch()
        tr = leadership(db)
        x = retests(db,tr,inverse(db))
        out, y = labels(db,x.e)
        z,seq = special(db,tr,x)
        model = learn('gru',z,seq,y,47,epochs=1)
        self.assertEqual(scores(model,z,seq).shape,(1,4))
        a, _ = aligned(db,tr,x)
        self.assertEqual(a['old'].shape,(1,103))
        self.assertEqual(a['context'].shape,(1,154))
        self.assertEqual(np.count_nonzero(a['padded'][:,103:]),0)
        np.testing.assert_array_equal(a['padded'][:,:103],a['old'])
        np.testing.assert_array_equal(a['context'][:,:103],a['old'])
        db.tape[db.lut[307:,3],C] = 34.
        db.tape[db.lut[307:,3],VOL] = 810000.
        b = leadership(db)
        r = retests(db,b,inverse(db))
        more,chart = special(db,b,r)
        np.testing.assert_array_equal(more,z)
        np.testing.assert_array_equal(seq,chart)

    def test_history(self):
        db=launch()
        tr=leadership(db)
        qs=db.lut[246:287,3]
        z=before(*(db.tape[qs,i][None,:] for i in (C,H,L,VOL)))
        anchor=db.lut[306,3]
        x=context(db,tr,np.array([anchor]))
        np.testing.assert_allclose(x[:,23:37],z,atol=1.e-7)
        db.tape[anchor,VOL]*=100.
        y=context(db,tr,np.array([anchor]))
        np.testing.assert_array_equal(x[:,23:],y[:,23:])
        self.assertNotEqual(x[0,11],y[0,11])
