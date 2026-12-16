import unittest
import numpy as np
from ..orders import execute,Bid
from ..outcome import play
from ..breadth import FIXED3
from .test_score_tape import history
from .scoregap import signals,matching,collapse,instrument


class GapTest(unittest.TestCase):
    def setUp(self):
        d,m,p=history()
        d.breadth=np.full((d.days,2),.2)
        d.breadth[15,0]=.5
        d.allowed[15]=True
        m.regime[15]=3
        p[14,:3]=90
        p[15,:]=-1
        p[15,3]=94
        p[-1,:]=95
        p[0,:]=-1
        d.x[:,44]=np.log1p(1.e10)
        self.s=signals(d,m,p.ravel())

    def test_dates(self):
        s=self.s
        self.assertEqual(np.flatnonzero(s.tests['blank']).tolist(),[150,151,152])
        for k in ('wake','zone','rise'):
            np.testing.assert_equal(s.tests['blank'],s.tests[k])

    def test_controls(self):
        s=self.s
        q=matching(s,'same')
        self.assertEqual(len(q.control),3)
        self.assertEqual(len(set(q.control)),3)
        self.assertFalse(np.isin(q.near,[150,151,152,153]).any())
        self.assertTrue(np.all(q.near//10==15))
        x=execute(s.db,s.i,Bid('open'))
        y=play(s.db,x,FIXED3)
        treated=instrument(s,q,y,False,False)
        comparison=instrument(s,q,y,True,False)
        self.assertEqual(treated.queue[15],q.order.tolist())
        self.assertEqual(comparison.queue[15],q.control.tolist())
        self.assertEqual((treated.daily,treated.seats,treated.cap),(2,2,.05))

    def test_concentration(self):
        t=np.repeat([0,3,7,11],[40,22,5,5])
        a=np.where(t==0,10.,-3.)
        b=np.zeros(len(t))
        whole=collapse(t,a,b)
        self.assertAlmostEqual(whole['deltaDate'],.25)
        self.assertAlmostEqual(whole['worst'],-3.)
        self.assertEqual(whole['better'],1)
        self.assertEqual(collapse(t,a,b,2)['n'],10)
        self.assertAlmostEqual(collapse(t,a,b,2)['mean'],-3.)
        self.assertNotIn('edge',collapse(t,a,b,3))
        self.assertEqual(collapse(t,a,b,5)['n'],0)

    def test_sparse(self):
        s=self.s
        s.missing[:]=False
        self.assertEqual(len(matching(s,'same').t),0)
        s.tests['none']=np.zeros(len(s.t),bool)
        q=matching(s,'none')
        self.assertEqual(q.near.shape,(0,3))
