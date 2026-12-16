"""Calendar leakage tests, matched inference and a tiny expanding-year fit."""
from datetime import date,timedelta
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from ..data import SEG,O,C,H,L,VOL
from ..lead.test_signals import panel
from ..pullback.events import Events
from ..pullback.walk import labels
from ..lead.counter import FIXED
from .bars import bounds,calendar,paths,bars,sequence
from .walk import train,forecasts,calibrate_past
from .measure import compare,exact_area,stats


def demo(n=4,d=1050):
    db=panel(d,n)
    start=date(2017,1,1)
    days=[start+timedelta(days=i) for i in range(d*2)]
    db.dates=[str(x).replace('-','') for x in days if x.weekday()<5 and x.day!=19][:d]
    db.year=np.array([int(s[:4]) for s in db.dates])
    def span(y,z):
        k=np.flatnonzero((db.year>=y)&(db.year<=z))
        return k[0],k[-1]
    db.span=span
    rng=np.random.default_rng(24)
    tape=db.tape.reshape(d,n,7)
    close=100*np.exp(np.cumsum(rng.normal(0,.024,(d,n)),axis=0))
    op=np.vstack((close[:1],close[:-1]))
    tape[:,:,O]=tape[:,:,5]=op
    tape[:,:,C]=close
    tape[:,:,H]=np.maximum(close,op)*1.01
    tape[:,:,L]=np.minimum(close,op)*.99
    tape[:,:,VOL]=rng.lognormal(12,.3,(d,n))
    return db


def sample(db):
    ids=np.flatnonzero((db.t>=265)&(db.t%3==0))
    px=db.tape[db.lut[db.t[ids],db.sid[ids]],C]
    return Events(ids,db.t[ids],db.sid[ids],px*1.09,db.t[ids]-1,px*.8,db.t[ids]-3)


class Clock(unittest.TestCase):
    def test_calendar(self):
        c=calendar(['20221223','20221228','20221229','20230102','20230104','20230106',
                    '20230109','20230110','20230112','20230113'])
        a,b=bounds(c,[7],2,'partial')
        self.assertEqual(a.tolist(),[[3,6]])
        self.assertEqual(b.tolist(),[[5,7]])
        a,b=bounds(c,[7],2,'week')
        self.assertEqual(a.tolist(),[[1,3]])
        self.assertEqual(b.tolist(),[[2,5]])
        with self.assertRaises(ValueError):bounds(c,[7],2,'friday')
        with self.assertRaises(ValueError):calendar(['20221224'])
        with self.assertRaises(ValueError):bounds(c,[3],3,'week')

    def test_ohlcv(self):
        db=demo()
        c=calendar(db.dates)
        ix=np.arange(2311,2377,3)
        for how in ('daily','week','partial','stale','five'):
            t=db.t[ix]
            a,b=bounds(c,t,40,how)
            x,prev=bars(db,c,ix,40,how,chunk=6)
            for j,sid in enumerate(db.sid[ix]):
                self.assertEqual(prev[j],db.tape[db.lut[a[j,0]-1,sid],C])
                for k in range(40):
                    q=db.tape[db.lut[a[j,k]:b[j,k]+1,sid]]
                    np.testing.assert_allclose(x[j,k],[q[0,O],q[-1,C],q[:,H].max(),q[:,L].min(),
                                                       q[:,VOL].mean(),len(q)])
        w,v=bars(db,c,ix,40,'week')
        d,u=bars(db,c,ix,40,'inside')
        np.testing.assert_array_equal(u,v)
        np.testing.assert_array_equal(w[:,-1,1],d[:,-1,1])
        np.testing.assert_array_equal(w[:,:,2].max(1),np.where(d[:,:,5]>0,d[:,:,2],0).max(1))
        np.testing.assert_allclose((w[:,:,4]*w[:,:,5]).sum(1),d[:,:,4].sum(1))
        self.assertTrue((paths(d,u)[d[:,:,5]==0]==0.).all())

    def test_prefix(self):
        db=demo()
        c=calendar(db.dates)
        t=next(i for i in range(700,710) if c.weekday[i] in (0,1))
        choose=np.nonzero(db.t==t)[0]
        keys=['week','daily','partial','five','inside','stale']
        before=[sequence(db,c,choose,h) for h in keys]
        db.tape[db.t>t,O:]*=50.
        c2=calendar(db.dates[:t+1])
        for h,old in zip(keys,before):
            np.testing.assert_array_equal(sequence(db,c2,choose,h),old)
        db.tape[db.t==t,C]*=1.4
        np.testing.assert_array_equal(sequence(db,c,choose,'week'),before[0])
        self.assertFalse(np.array_equal(sequence(db,c,choose,'partial'),before[2]))
        db.tape[db.t==t-10,SEG]=0
        with self.assertRaises(ValueError):sequence(db,c,choose,'week')

    def test_calibration(self):
        db=demo()
        e=sample(db)
        years=[2019,2020]
        out,y=labels(db,e,FIXED)
        seq=sequence(db,calendar(db.dates),e.ix,'week')
        with patch('swing_lab.multiscale.walk.emit') as log:
            v=train(db,e,out.fill,y,seq,'week',kinds=('cnn',),seeds=(33,),epochs=1,years=years)
        self.assertEqual(len(log.call_args_list),2)
        self.assertTrue(all(x.kwargs['opened']>x.kwargs['through'] for x in log.call_args_list))
        f=forecasts(db,e,out.fill,y,{'a':v},years=years)['a']
        s=db.year[e.t]==2020
        self.assertFalse(f.pick[db.year[e.t]<2020].any())
        y[s]=1-y[s]
        r=calibrate_past(db,e.t,y[:,0],out.fill,f.raw,years=years)
        np.testing.assert_array_equal(r.p,f.p)
        np.testing.assert_array_equal(f.pick,r.pick)
        self.assertTrue(np.isfinite(f.p[s]).all())

    def test_auc(self):
        t=np.repeat(np.arange(100),3)
        y=np.tile([True,False,True],100)
        table=dict(equal=np.ones(len(y)),up=y.astype(float),down=1.-y)
        for f in [compare(t,y,table,(0,99),'equal',reps=40),
                  exact_area(t,y,table,(0,99),'equal',20,80)]:
            for r,v in zip(f,[0,.5,-.5]):
                np.testing.assert_allclose(np.asarray(r['diff']).flat[0],v,atol=1e-9)
                self.assertEqual(r['n'],300)

class MatchedBars(unittest.TestCase):
    def test_matching(self):
        from .horizon import repeated
        db=demo()
        c=calendar(db.dates)
        ids=np.arange(1516,1647)
        w,v=bars(db,c,ids)
        x=paths(w,v)
        z=repeated(x,w[:,:,5])
        d,prev=bars(db,c,ids,how='inside')
        np.testing.assert_array_equal(prev,v)
        for i in range(len(ids)):
            count=w[i,:,5].astype(int)
            keep=d[i,:,5]>0
            np.testing.assert_array_equal(z[i,keep],np.repeat(x[i],count,axis=0))
            self.assertTrue((z[i,~keep]==0).all())
        with self.assertRaises(ValueError):repeated(x,w[:,:,5]*0)

    def test_stale(self):
        db=demo()
        c=calendar(db.dates)
        days=np.arange(340,350)
        a,b=bounds(c,days,40,'stale')
        v,w=bounds(c,days,40,'week')
        np.testing.assert_array_equal(b[:,-1],w[:,-1])
        t=days[c.weekday[days]==4]
        for how in ('daily','five','partial','friday'):
            aa,bb=bounds(c,t,40,how)
            np.testing.assert_array_equal(bb[:,-1],t)
