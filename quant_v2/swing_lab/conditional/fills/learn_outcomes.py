"""Outcome-only arrays. Never passed to the predictor on a test date."""
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
from ...data import O,C,H,L,SEG,RAW,FEE,HOLD
from ...evaluate import emit
from ...rebuild.book import TESTS
from ..orders import execute,Bid
from ..ledger import Order
from .hold_trials import tables

ENTRIES=('B','touch')


@dataclass
class Target:
    net:np.ndarray     # zero for unfilled, unresolved at T+20 unknown
    fill:np.ndarray
    cancel:np.ndarray  # did not have an admissible trigger after rounding
    broken:np.ndarray


def sources(db,ix):
    terms=TESTS['strict']
    bid=Bid('plus1',slip=terms.costs.slip,cross=terms.costs.through)
    # The unit ticket does not depend on the portfolio choice of caps.
    a=SimpleNamespace(db=db,ix=ix,bid=bid,terms=terms,weights=np.full(len(ix),.1),
                      base=execute(db,ix,bid))
    return tables(a)


def outcomes(db,src,late):
    """At T+20 even a locked position is not allowed to consult T+21."""
    x=src.y.start
    costs=src.classic.costs
    ix=x.ix
    n=len(ix)
    if max(x.t)+HOLD>=db.days:raise ValueError('incomplete horizon')
    filled=x.fill
    reached=x.price<=x.cap
    if np.any(filled&~reached):raise ValueError('invalid price')
    bar=db.tape[db.lut[x.t+1,x.sid]]
    if late:
        basis=np.where(filled,x.raw/x.ratio,1.)
        raw=x.raw
    else:
        basis=np.where(filled,bar[:,O],1.)
        raw=bar[:,RAW]
    unit=raw/np.where(filled,x.raw*(1+FEE),1.)
    net=np.where(filled,np.nan,0.)
    active=filled.copy()
    broke=np.zeros(n,bool)
    mark=np.ones(n)
    stop=1-db.stops[ix]
    sell=np.zeros(n,bool)
    for h in range(1,HOLD+1):
        d=x.t+h
        candle=db.tape[db.lut[d,x.sid]]
        broke|=active&(candle[:,SEG]!=x.seg)
        fee=db.tax[d]+FEE
        if h==HOLD:
            forced=active&broke
            net[forced]=(unit*mark*(1-costs.cut)*(1-fee-costs.slip))[forced]-1
            active&=~forced
        good=active&~broke
        op,cl,high,lo=(candle[:,O:L+1]/basis[:,None]).T
        if late and h==1:op,high=np.ones(n),cl
        limit=(high==lo)&(high<.72*mark)
        usable=good&~limit
        target=np.maximum(op,high/(1+costs.through))>=1.15-1.e-10
        executed=usable&(sell|target|(h==HOLD))
        q=np.where(sell,op,np.where(target,np.maximum(op,1.15),cl))
        net[executed]=(unit*q*(1-costs.slip)*(1-fee))[executed]-1.
        active&=~executed
        sell|=usable&active&(cl<=stop+1.e-10)
        mark[good]=cl[good]
    if np.any(~np.isfinite(net)!=active):raise ValueError('maturity')
    if (net[~active]<-1.000001).any():raise ValueError('price')
    return Target(net,filled,~reached,broke)


def individual(db,src,j):
    """Independent scalar check against the original Lot, with no terminal override."""
    x=src.y.start
    ix=src.ids[j]
    t=db.t[ix]
    obj=Order(src,j,ix,1,x.reserve[j],t+1).activate(db,t+1)
    if obj is None:return False,0.
    for h in range(1,HOLD+1):
        z=obj.update(t+h,False)
        if z is not None:return True,z.pnl
    return True,np.nan


def clipped(a):
    y=np.clip(a,-.07,.15)
    return y+.5*np.minimum(y,0.)


def archive(db,top,batch=20000):
    # Neither coverage nor survival can change the names supplied to scoring.
    all_ix=np.flatnonzero((db.year[db.t]>=2014)&(db.t+HOLD<db.days))
    box={k:Target(np.full(db.n,np.nan),*[np.zeros(db.n,bool)for _ in range(3)]) for k in ENTRIES}
    checked={k:0 for k in ENTRIES}
    b=np.zeros(db.n,bool)
    b[[i for row in top for i in row]]=True
    for start in range(0,len(all_ix),batch):
        ix=all_ix[start:start+batch]
        for k,v in sources(db,ix).items():
            row=outcomes(db,v,k=='touch')
            test=np.arange(len(ix))%199==0
            test|=b[ix]|row.broken|~np.isfinite(row.net)
            sel=np.flatnonzero(test)
            actual=[individual(db,v,j) for j in sel]
            if actual:
                assert np.array_equal(row.fill[sel],[a for a,c in actual])
                np.testing.assert_allclose(row.net[sel],[c for a,c in actual],atol=1.e-8,rtol=0.,equal_nan=True)
            checked[k]+=len(sel)
            for f in ('net','fill','cancel','broken'):
                getattr(box[k],f)[ix]=getattr(row,f)
    for k,x in box.items():
        for group,i in [('whole',all_ix),('B',all_ix[b[all_ix]])]:
            m=x.net[i]
            on=x.fill[i]
            orig=db.utility[i]
            good=np.isfinite(orig)&np.isfinite(m)
            purchase=good&on
            emit('rsObjectiveInput',entry=k,group=group,n=len(i),tested=checked[k] if group=='whole'else len(i),
                fill=on.sum(),void=x.cancel[i].sum(),lost=np.sum(~np.isfinite(m)),broken=x.broken[i].sum(),
                known=good.sum(),oldLost=np.sum(~np.isfinite(orig)),newKnown=(~np.isfinite(orig)&np.isfinite(m)).sum(),
                opp=100*np.nanmean(m),trade=100*np.nanmean(m[on]),
                different=(np.sign(orig[good])!=np.sign(m[good])).sum(),pairs=purchase.sum(),
                signTrade=(np.sign(orig[purchase])!=np.sign(m[purchase])).sum(),
                prior=100*np.mean(orig[good]),aligned=100*np.mean(clipped(m[good])),
                unitLoss=100*np.mean(m[good]<0),refLoss=100*np.mean(orig[good]<0))
    return box
