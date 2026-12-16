import unittest
import numpy as np
from ..lead.signals import leadership
from .test_calendar import demo
from .friday import test_week as signal,cohort
from .bars import calendar


class Friday(unittest.TestCase):
    def test_dip(self):
        x=np.ones((4,40,6))*100
        x[:,37:38,1]=140.
        x[:,38:,1]=130.
        x[1,38,1]=110
        x[2,-1,1]=139
        x[3,-1,1]=160
        x[:,-2:,4]=50.
        ok,k,p,l,v,t=signal(x)
        np.testing.assert_array_equal(ok,[True,False,False,False])
        self.assertEqual(k[0],37)
        self.assertAlmostEqual(v[0],.5)
        self.assertTrue(t[0])

    def test_frozen(self):
        db=demo(20)
        cal=calendar(db.dates)
        valid=leadership(db).valid
        a=cohort(db,cal,valid)[0]
        db.tape[db.t>805,1:]*=2
        b=cohort(db,cal,valid)[0]
        np.testing.assert_array_equal(a.ix[a.t<=805],b.ix[b.t<=805])
        self.assertGreater(len(a),10)
        self.assertTrue((cal.weekday[a.t]==4).all())
        for k in np.unique(a.sid):
            j=a.sid==k
            self.assertTrue((np.diff(a.t[j])>10).all())
            self.assertTrue((np.diff(a.day[j])>0).all())
