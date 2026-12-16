import unittest
from unittest.mock import patch
import numpy as np
from ..data import O,C,H,L,VOL,RAW
from ..lead.signals import leadership
from ..lead.counter import FIXED
from ..pullback.outcomes import play
from .bars import calendar
from .cup import scan,take,annotate,form
from .test_calendar import demo
from .formation import matched


def chart(weekly=False,point=False):
    m,unit=(42,1) if weekly else (206,5)
    p=m-1-2*unit
    q=p-12*unit
    c=np.empty(m)
    c[:q+1]=np.linspace(51,100,q+1)
    x=np.linspace(-1,1,p-q+1)
    c[q:p+1]=75+25*(x**2 if not point else np.abs(x)**.4)
    c[p+1:]=np.interp(np.arange(1,2*unit+1),[0,unit,2*unit],[100.,94.,98.])
    v=np.where(np.arange(m)>p,60.,100.)
    return np.column_stack([c,c,c*1.004,c*.996,v,np.full(m,5 if weekly else 1)])


class Structure(unittest.TestCase):
    def test_geometry(self):
        for weekly in (False,True):
            x=np.stack([chart(weekly),chart(weekly,True),chart(weekly),chart(weekly)])
            x[2,-1,3]=61.
            x[3,-2:,4]=1200.
            z,r=form(x,weekly)
            np.testing.assert_array_equal(z['strict'],[True,False,False,True])
            self.assertTrue(z['pointed'][1])
            np.testing.assert_array_equal(z['quiet'],[True,False,False,False])
            self.assertAlmostEqual(r['location'][0],.5)
            self.assertAlmostEqual(r['relative'][0],.6)
            x[:,:,0:4]*=10
            x[:,:,4]*=5
            np.testing.assert_array_equal(z['strict'],form(x,weekly)[0]['strict'])

    def test_decision(self):
        db=demo(d=620)
        c=calendar(db.dates)
        j=333
        q=chart()
        t=db.tape.reshape(db.days,4,7)
        t[j-205:j+1,0,O:L+1]=q[:,:4]
        t[j-205:j+1,0,RAW]=q[:,0]
        t[j-205:j+1,0,VOL]=q[:,4]
        t[j+1,0,O:]=[99.,106.,108.,98.,99.,500.]
        valid=db.t>251
        sample=scan(db,valid,c)
        pos=np.flatnonzero((sample.e.t==j)&(sample.e.sid==0))
        self.assertEqual(len(pos),1)
        self.assertTrue(sample.mask['strict'][pos[0]])
        check=scan(db,valid,c,confirm=True)
        pos=np.flatnonzero((check.e.t==j+1)&(check.e.sid==0))
        self.assertEqual(len(pos),1)
        self.assertTrue(check.mask['launch'][pos[0]])
        before=sample.e.ix[sample.e.t<=j]
        t[j+1:,:,O:]*=.70
        new=scan(db,valid,c)
        np.testing.assert_array_equal(before,new.e.ix[new.e.t<=j])
        self.assertFalse(np.any(scan(db,valid,c,confirm=True).e.ix==(j+1)*4))

    def test_scan(self):
        db=demo(12)
        tr=leadership(db)
        c=calendar(db.dates)
        for kind in [False,True]:
            raw=annotate(scan(db,tr.valid,c,True,kind),tr,np.ones(db.n,bool),db)
            sample=take(raw)
            self.assertTrue((c.weekday[sample.e.t]==4).all())
            self.assertTrue((sample.e.day<=sample.e.t).all())
            if kind:
                px=db.tape[db.lut[sample.e.t,sample.e.sid],C]
                self.assertTrue((sample.e.peak<px).all())
            for k in np.unique(sample.e.sid):
                self.assertTrue((np.diff(sample.e.t[sample.e.sid==k])>10).all())
        zero=take(raw,raw.mask['all']&False)
        self.assertEqual(len(zero.e),0)

    def test_match(self):
        db=demo(50,650)
        tr=leadership(db)
        s=scan(db,tr.valid,calendar(db.dates))
        s.mask['A']=s.e.sid<10
        out=play(db,s.e,FIXED)
        with patch('swing_lab.multiscale.formation.emit') as log:
            matched(db,s,out,'A','all',tr,'all',(0,649))
            row=log.call_args.kwargs
            np.testing.assert_allclose(row['ours']-row['other'],row['diff'])
            self.assertGreaterEqual(row['offered'],row['paired'])
