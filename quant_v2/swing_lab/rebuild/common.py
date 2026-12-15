"""Completely cash-reset development experiments. Do not expose later results."""
import numpy as np

from ..account import simulate
from ..evaluate import emit
from ..data import HOLD
from .book import Strategy, replay, record, TESTS

DEV = {'dev': (2016,2023), 'old': (2016,2018), 'mid': (2019,2021), 'recent': (2022,2023)}
AGES = range(2016,2024)


def truncate(db,last=2023):
    """Development cannot use later labels, scores, prices or calendar length."""
    end = db.span(2016,last)[1]+1
    for name in ('dates','year','tax','lut','breadth','allowed'):
        setattr(db,name,getattr(db,name)[:end])
    db.ptr = db.ptr[:end+1]
    db.days,db.n = end,int(db.ptr[-1])
    db.tape = db.tape[:db.lut.max()+1]
    for name in ('sid','x','t','stops','z','utility','net','base'):
        setattr(db,name,getattr(db,name)[:db.n])
    for arr in (db.net,db.utility):
        arr[db.ptr[end-HOLD]:] = np.nan
    assert len(db.t)==len(db.sid)==db.n and db.year.max()==last


def train(db):
    db.train_b(first=2016, decay={'H3':(2011,3,.03)})
    return {'B':db.base,'H3':db.windows['H3']}


def by_day(db,score):
    """Map same-day ranks to (session, symbol). 1 is best, 0 unavailable."""
    out = np.zeros(db.lut.shape,dtype='f4')
    for t in np.flatnonzero(db.year>=db.first):
        sl=db.sl(t)
        z=score[sl]
        assert np.isfinite(z).all()
        order=np.lexsort((-db.x[sl,44],-z))
        out[t,db.sid[sl][order]] = np.arange(len(z),0,-1)/len(z)
    return out


def states(db):
    a,b=db.breadth.T
    def back(x,k):
        return np.r_[np.repeat(x[0],k),x[:-k]]
    low=np.minimum.reduce([back(a,k) for k in range(1,11)])
    high=np.maximum.reduce([back(a,k) for k in range(1,11)])
    return dict(fast=a,slow=b,delta=a-back(a,1),move=a-back(a,5),low=low,high=high)


def top(db,score,n=10):
    return db.top(score,n=n,allowed=np.ones(db.days,bool))


def allow(orders,days):
    return [row if yes else [] for row,yes in zip(orders,days,strict=True)]


def audit(db):
    rows=db.top(db.base)
    ref=simulate(db,rows,(2016, int(db.year.max())))
    ours=replay(db,Strategy(rows),db.span(2016,int(db.year.max())))
    np.testing.assert_allclose(ours.nav,ref.nav,rtol=0,atol=1e-5)
    assert [(u.ix,u.day,u.end,u.qty,u.reason) for u in ours.trades]==[
            (u.ix,u.day,u.end,u.qty,u.reason) for u in ref.trades]
    emit('rAudit',last=db.dates[-1],n=len(ours.trades),days=len(ours.nav)-1,
         maxGap=np.abs(ours.nav-ref.nav).max(),cagr=ours.metrics()['cagr'])


def development(db,tag,specs,yearly=True):
    assert db.year.max()==2023
    fields='cagr dd total n avg win sharpe exposure worst worstday gain loss days turn rotate reduce break target stop'.split()
    for name,spec in specs.items():
        for period,years in DEV.items():
            for key in (('std','cost','lag','strict','hard') if period=='dev' else ('std',)):
                r=replay(db,spec,db.span(*years),TESTS[key])
                summary=record(r)
                emit('rDev',family=tag,mode=name,period=period,test=key,**{k:summary[k] for k in fields})
        if yearly:
            out=[]
            for yr in AGES:
                r=replay(db,spec,db.span(yr,yr))
                a=r.metrics()
                out.append([a[k] for k in ['total','dd','n','avg']])
            emit('rAnnual',family=tag,mode=name,years=out)
    print('REBUILD_DEVELOPMENT',tag,len(specs),db.dates[-1],flush=True)
