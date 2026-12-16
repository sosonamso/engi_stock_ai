"""Causal closing balance, non-traded index proxies and statistical diagnostics."""
from datetime import date
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from ..benchmarks import INDEX
from ..observations import extra
from .fast import ticket


def calendar(db,path='rs_index.json'):
    raw=json.loads(Path(path).read_text())
    if len(raw)!=2:raise ValueError('two complete index histories required')
    a=int(np.searchsorted(db.dates,'20150101'))
    closing=[]
    for key,digest in INDEX.items():
        quotes=raw[key]
        if [r[0] for r in quotes]!=list(db.dates[a:]):raise ValueError('session alignment')
        msg='\n'.join(k+''.join('|%.2f'%i for i in q) for k,*q in quotes)
        if sha256(msg.encode()).hexdigest()!=digest:raise ValueError('changed price index')
        c=np.array([r[4] for r in quotes])
        if not np.isfinite(c).all() or c.min()<=0:raise ValueError('index levels')
        closing.append(c)
    x=np.full((db.days,2),np.nan)
    x[a:]=np.column_stack(closing)
    return x


def positions(db,r,sources):
    """Holdings at each close from separate one-share marks and cash flows.
    Retrospective ticket matching is not used to fund or sort a later order.
    """
    n=r.last-r.t0+1
    holdings=np.zeros((n,2))
    cash=np.zeros(n)
    cash[0]=r.nav[0]
    book={}
    data=extra(db)
    for s in sources:
        for row in s.queue[r.t0:r.last]:
            for j in row:
                ix=s.ids[j]
                if ix in book:raise ValueError('order identity')
                book[ix]=(s,j)
    for tr in r.trades:
        s,j=book[tr.ix]
        a,b=tr.day-r.t0,tr.end-r.t0
        assert 1<=a<=b<n and db.t[tr.ix]==tr.day-1
        w=ticket(db,s,j,r.last)
        assert len(w.marks)==b+1-a
        assert abs(w.cost*tr.qty-tr.cost)<.01 and abs(w.marks[-1]*tr.qty-tr.proceeds)<.01
        board=int(data[db.lut[tr.day-1,w.k],1])
        assert board in (0,1)
        cash[a]-=tr.cost
        cash[b]+=tr.proceeds
        holdings[a:b,board]+=np.array(w.marks[:-1])*tr.qty
    equity=r.nav[1:]
    cash=np.cumsum(cash)
    error=np.max(np.abs(cash+holdings.sum(1)-equity))
    assert error<.02 and np.min(cash)>=-.01 and np.min(holdings)>=0.
    assert np.max(holdings[[0,-1]])==0 and np.min(equity)>0
    return holdings/equity[:,None],error


def streams(price):
    """First interval starts AFTER the first decision close."""
    if price.shape[1]!=2 or not np.isfinite(price).all() or np.min(price)<=0:raise ValueError('missing level')
    x=price/price[:1]
    move=x[1:]/x[:-1]-1
    half=x.mean(axis=1)
    equal=move.mean(axis=1)
    return dict(kospi=move[:,0],kosdaq=move[:,1],mix=half[1:]/half[:-1]-1,daily=equal,
                half=equal*.5),move


def allocation(weights,ret):
    if ret.shape!=weights.shape or not np.isfinite(ret+weights).all():raise ValueError('calendar')
    mean=weights.mean(axis=0)
    amount=weights.sum(axis=1)
    if np.any(weights<0) or amount.max()>1+1.e-9:raise ValueError('unfunded')
    scale=mean/sum(mean) if sum(mean)>0 else np.full(2,.5)
    fixed=ret@mean
    deployed=(ret@scale)*amount
    matched=(ret*weights).sum(axis=1)
    return fixed,deployed,matched


def rate(x,years):
    return 100*np.expm1(np.sum(np.log1p(x))/years)


def snapshot(x,years):
    if np.min(x)<=-1 or not np.isfinite(x).all() or years<=0:raise ValueError('return')
    w=np.r_[1.,np.cumprod(1.+x)]
    underwater=w/np.maximum.accumulate(w)-1
    trough=np.argmin(underwater)
    peak=int(np.argmax(w[:trough+1]))
    recovery=np.flatnonzero(w[trough:]>=w[peak])
    sd=x.std(ddof=1)
    return dict(total=100*(w[-1]-1),cagr=rate(x,years),dd=100*underwater[trough],
        volatility=np.sqrt(252)*sd*100,sharpe=np.sqrt(252)*x.mean()/sd if sd else None,
        worst=100*x.min(),tail=100*np.mean(np.sort(x)[:int(np.ceil(.05*len(x)))]),
        falling=trough-peak,under=trough-peak+recovery[0] if len(recovery) else None,
        cut=100*np.mean(underwater<-.1))


def attribution(x,w,ret,years):
    a,b,c=allocation(w,ret)
    levels=[rate(y,years) for y in [a,b,c,x]]
    d,e,f=np.diff(levels)
    return dict(kospi=100*w[:,0].mean(),kosdaq=100*w[:,1].mean(),held=100*w.sum(axis=1).mean(),
        empty=100*(w.sum(axis=1)==0).mean(),static=levels[0],timed=levels[1],twin=levels[2],
        vary=d,rotate=e,residual=f,active=levels[3],tracking=np.sqrt(252)*np.std(x-c,ddof=1)*100)


def factor(y,ret,lag,years):
    """Annualized arithmetic intercept. Bartlett HAC without df correction."""
    n=len(y)
    x=np.column_stack((np.ones(n),ret))
    if len(x)!=n or np.linalg.matrix_rank(x)!=3 or not 0<=lag<n:raise ValueError('index model')
    coeff=np.linalg.lstsq(x,y,rcond=None)[0]
    residual=y-x@coeff
    total=np.sum((y-y.mean())**2)
    # First row of OLS influence for the intercept, retaining the exact design.
    psi=residual*(x@np.linalg.inv(x.T@x)[:,0])
    v=psi@psi
    for i in range(1,lag+1):
        v+=2*(1-i/(lag+1))*(psi[i:]@psi[:-i])
    lift=100*n/years
    assert v>=-1.e-15
    a=lift*coeff[0]
    se=lift*np.sqrt(max(0.,v))
    return dict(intercept=a,market=coeff[1],growth=coeff[2],r2=1-residual@residual/total if total else None,
             se=se,range=[a-1.96*se,a+1.96*se])


def annual_cash(dates,rate=.02):
    u=np.array([date.fromisoformat(t).toordinal() for t in dates])
    days=np.diff(u)
    if np.min(days)<1:raise ValueError('nonmonotone')
    return np.expm1(np.log1p(rate)*days/365.25)


def months(r,dates):
    """Cumulative values at period ends, first decision close = 1."""
    if len(dates)!=len(r)+1:raise ValueError('length')
    u=np.array([d[:6] for d in dates])
    ix=np.r_[u[1:]!=u[:-1],True]
    return np.r_[1.,np.cumprod(1+r)][ix]


def paired(growth,names,pairs,block,reps):
    """Differences in CAGR spreads, preserving realized weights in both paths."""
    if len(set(names))!=len(names):raise ValueError('identity')
    hits=[(names.index(a),names.index(b),names.index(c),names.index(d)) for a,b,c,d in pairs]
    point=growth[0]
    trial=growth[1:]
    a,b,c,d=np.array(hits).T
    delta=point[a]-point[b]-point[c]+point[d]
    cross=trial[:,a]-trial[:,b]-trial[:,c]+trial[:,d]
    sd=cross.std(axis=0,ddof=1)
    high=(np.abs(cross-delta)/np.where(sd>1.e-9,sd,np.inf)).max(1)
    cut=np.quantile(high,.95)
    for key,x,y,s in zip(pairs,delta,cross.T,sd):
        yield dict(mode=key[0],control=key[2],block=block,reps=reps,pairs=len(pairs),
            diff=x,interval=np.percentile(y,[2.5,97.5]),simultaneous=[x-s*cut,x+s*cut])


def residual_bands(x,years,names,pairs,block,reps):
    """Paired circular sequences using prefix sums to avoid allocating a price cube."""
    n=len(x)
    if not 0<block<=n or reps<2:raise ValueError('resampling')
    rng=np.random.default_rng(20261216+block+n)
    k=(n+block-1)//block
    starts=rng.integers(0,n,(reps,k))
    widths=np.full(k,block,int)
    widths[-1]=n-block*(k-1)
    prefix=np.vstack([np.zeros(x.shape[1]),np.cumsum(np.vstack([x,x[:block]]),axis=0)])
    sums=np.sum(prefix[starts+widths]-prefix[starts],axis=1)
    growth=100*np.expm1(np.vstack([x.sum(0),sums])/years)
    yield from paired(growth,names,pairs,block,reps)
