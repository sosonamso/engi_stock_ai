"""Independent bounded targets. A label for T never looks beyond T+h."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ...data import SEG,O,C,H,L,RAW,FEE,HOLD
from ...rebuild.book import TESTS
from ...evaluate import emit
from ..opportunity import labels
from ..ledger import original
from ..outcome import play
from ..breadth import NORMAL
from ..orders import Bid,execute
from .hold_points import historical


def bounded(db,i,terms=TESTS['strict']):
    """Opening account in original quote units. No look past day 20.
    This is the B reference, not the point study's other shorter exits.
    """
    t=db.t[i]
    if not np.all(t+HOLD<db.days):raise ValueError('maturity')
    k=db.sid[i]
    prev=db.tape[db.lut[t,k]]
    first=db.tape[db.lut[t+1,k]]
    basis=first[:,O]
    factor=prev[:,RAW]/prev[:,O]
    other=first[:,RAW]/np.maximum(basis,1.e-14)
    cap=prev[:,C]*(1+terms.ceiling)
    fill=(first[:,SEG]==prev[:,SEG])&(basis>0)&(basis<=cap)&(basis<1.28*prev[:,C])
    fill&=(first[:,RAW]<=cap*prev[:,RAW]/prev[:,O])&(abs(factor-other)<=1.e-6*np.maximum(factor,other))
    cost=terms.costs
    n=len(i)
    live=fill.copy()
    pending=np.zeros(n,bool)
    broken=np.zeros(n,bool)
    mark=np.ones(n)
    out=np.zeros(n)
    stop=1-db.stops[i]
    start=np.where(fill,basis,1.)
    deferred=np.zeros(n,bool)
    for age in range(1,HOLD+1):
        v=t+age
        bar=db.tape[db.lut[v,k]]
        broken|=live&(bar[:,SEG]!=prev[:,SEG])
        op,cl,hi,lo=bar[:,O:L+1].T/start
        block=(hi==lo)&(hi<.72*mark)
        valid=live&~broken
        hit=np.maximum(op,hi/(1+cost.through))>=1.15-1.e-10
        act=valid&~block
        sell=act&(pending|hit|(age==HOLD))
        px=np.where(pending,op,np.where(hit,np.maximum(op,1.15),cl))
        out[sell]=px[sell]*(1-cost.slip)*(1-FEE-db.tax[v[sell]])
        live&=~sell
        pending|=act&(cl<=stop+1.e-10)
        mark[valid]=cl[valid]
        if age==HOLD:
            deferred=live&~broken
            out[live]=mark[live]*(1-cost.cut)*(1-FEE-cost.slip-db.tax[v[live]])
    gain=np.where(fill,100*(out/((1+cost.slip)*(1+FEE))-1),0.)
    assert np.isfinite(gain).all()
    return fill,gain,broken,deferred


def make(db,mon):
    """Keep whole test years together. Right censored tails remain unlabelled."""
    i=np.flatnonzero(db.year[db.t]>=2019)
    t=db.t[i]
    assert np.array_equal(i,np.arange(i[0],db.n))
    y={h:np.full(len(i),np.nan) for h in (1,5,HOLD)}
    legacy=np.full(len(i),np.nan)
    filled={h:np.zeros(len(i),bool) for h in y}
    broken=np.zeros(len(i),bool)
    deferred=np.zeros(len(i),bool)
    for b in range(int(t[0]),db.days-HOLD):
        legacy[db.ptr[b]-i[0]:db.ptr[b+1]-i[0]]=100*historical(db,b)
    for left in range(0,len(i),50000):
        idx=np.arange(left,min(left+50000,len(i)))
        x=execute(db,i[idx],Bid('open'))
        for h in (1,5):
            outcome=play(db,x,replace(NORMAL,hold=h,recovery=''))
            ok=t[idx]+h<db.days
            y[h][idx[ok]]=outcome.net[ok]*100
            filled[h][idx[ok]]=outcome.fill[ok]
        good=idx[t[idx]+HOLD<db.days]
        filled[HOLD][good],y[HOLD][good],broken[good],deferred[good]=bounded(db,i[good])
    for h,rate in y.items():
        assert np.array_equal(np.isfinite(rate),t+h<db.days)
    random=(i%199==0)
    high=mon.points[i]>=90
    admitted=(mon.rank[i]<=10)&db.allowed[t]
    test=np.flatnonzero((random|high|admitted|broken|deferred)&np.isfinite(y[HOLD]))
    u=labels(db,original(db,[]),i[test])
    np.testing.assert_array_equal(filled[HOLD][test],u.fill)
    np.testing.assert_allclose(y[HOLD][test],100*u.gain,rtol=0,atol=1.e-7)
    emit('rsPointVerify',n=len(i),valid=np.isfinite(y[HOLD]).sum(),compared=len(test),
        affected=broken.sum(),terminal=deferred.sum(),maxError=np.abs(y[HOLD][test]-100*u.gain).max())
    return SimpleNamespace(db=db,i=i,t=t,raw=db.base[i],year=db.year[t],bucket=mon.bucket[i],states=mon.regime[t],
        top=admitted,points=mon.points[i],returns=y,filled=filled,legacy=legacy,broken=broken,deferred=deferred)


def masks(z):
    pt=z.points
    return dict(all=pt>=0,base=z.top&(pt>=0),low=(pt>=0)&(pt<50),med=(pt>=50)&(pt<70),
       upper=(pt>=70)&(pt<90),high=pt>=90,exact=pt==94,off=(pt>=90)&(z.states<3),
       sparse=pt<0,unscoredTop=z.top&(pt<0),other=(pt>=90)&(pt!=94))
