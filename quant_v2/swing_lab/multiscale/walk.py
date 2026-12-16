"""One expanding-year fit per model and seed. No terminal test tuning."""
from dataclasses import dataclass
import hashlib
import numpy as np

from ..evaluate import emit
from ..pullback.model import (DEEP, moments, scale, learn, scores, platt, calibrate)
from ..pullback.walk import SEEDS, folds
from ..pullback.metrics import auc
from ..lead.statistics import observed
from ..lead.explain import costlier
from ..lead.counter import FIXED
from ..pullback.outcomes import play
from dataclasses import replace

YEARS=range(2019,2027)
SPANS=dict(test=(2024,2026),prior=(2020,2023),since=(2020,2026))
TIME=replace(FIXED,gain=100.)
LONG=replace(FIXED,gain=.30,days=20)
HARD=costlier(FIXED)


@dataclass
class Score:
    raw: np.ndarray
    p: np.ndarray
    pick: np.ndarray
    def subset(self,q):
        return Score(self.raw[q],self.p[q],self.pick[q])


def calibrate_past(db,t,y,eligible,vals,*,lag=10,years=YEARS,mode='',trace=False):
    """Only the empirical distribution of past scores sets a cut, before fills."""
    p=np.full(len(t),np.nan)
    pick=np.zeros(len(t),bool)
    for yr in years:
        start,end=db.span(yr,yr)
        valid=np.isfinite(vals)
        hist=(t+lag<start)&valid
        train=hist&eligible
        test=(t>=start)&(t<=end)&valid
        if not test.any():continue
        coeff=platt(vals[train],y[train])
        threshold=np.quantile(vals[hist],.90) if hist.sum()>=50 else np.inf
        p[test]=calibrate(vals[test],coeff)
        pick[test]=vals[test]>=threshold
        if trace:
            emit('mxCalibration',mode=mode,year=yr,prior=train.sum(),offered=hist.sum(),
                 intercept=coeff[0],slope=coeff[1],q=threshold,selected=pick[test].sum())
    return Score(vals,p,pick)


def seal(model):
    h=hashlib.sha256()
    for w in model.params:
        h.update(str(w.shape).encode())
        h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


def train(db,e,eligible,y,seq,name,*,x=None,lag=10,years=YEARS,kinds=DEEP,
          seeds=SEEDS,epochs=6,shift=0,learner=None,metric=0,sample=None,
          locked=False,trace=True):
    """Out-of-year head values by seed and architecture. Optional sampler
    sees previously matured fills only. A locked model reuses the 2024 fit.
    """
    if x is None:x=np.zeros((len(e),1),dtype='f4')
    if (np.diff(e.t)<0).any() or len(y)!=len(x) or len(e)!=len(y):
        raise ValueError('example order')
    if seq is not None and (len(seq)!=len(y) or not np.isfinite(seq).all()):
        raise ValueError('sequence')
    raw=np.full((len(e),len(seeds),len(kinds),4),np.nan)
    cached={}
    for yr in years:
        start,end=db.span(yr,yr)
        tr,te,_=folds(e,eligible,start,end,lag)
        if not len(te):continue
        if sample is not None:tr=sample(tr,yr)
        assert len(tr)>=30 and (e.t[tr]+lag<start).all()
        cache=locked and yr>2024
        if cache:tr=cached['tr']
        if locked and yr==2024:cached['tr']=tr
        norm=moments(x[tr])
        a,b=scale(x[tr],norm),scale(x[te],norm)
        pre=seq[tr] if seq is not None and not cache else None
        new=seq[te] if seq is not None else None
        target=y[tr]
        hashes=[]
        width=[]
        for iseed,seed in enumerate(seeds):
            for j,kind in enumerate(kinds):
                ix=DEEP.index(kind) if kind in DEEP else 0
                if not cache:
                    worker=learner if learner is not None else learn
                    net=worker(kind,a,pre,target,yr*10000+seed+shift+ix,epochs=epochs)
                    if locked and yr==2024:cached[iseed,j]=net
                else:
                    net=cached[iseed,j]
                raw[te,iseed,j,:]=scores(net,b,new)
                hashes.append(seal(net))
                width.append(sum(v.size for v in net.params))
        assert np.isfinite(raw[te]).all()
        if trace:
            emit('mxFold',mode=name,year=yr,train=len(tr),test=len(te),opened=int(db.dates[start]),
                 through=int(db.dates[np.max(e.t[tr])+lag]),positive=target[:,metric].mean(),
                 models=len(hashes),width=x.shape[1],dims=seq.shape[1:] if seq is not None else [],
                 parameters=width[:len(kinds)],digest=hashlib.sha256(''.join(hashes).encode()).hexdigest(),
                 frozen=int(cache))
    return raw


def forecasts(db,e,eligible,y,bank,lag=10,years=YEARS,trace=(),head=0):
    result={}
    for name,raw in bank.items():
        v=raw.mean((1,2))[:,head] if raw.ndim==4 else raw
        if v.shape!=(len(e),):raise ValueError('score')
        result[name]=calibrate_past(db,e.t,y[:,head],eligible,v,lag=lag,years=years,
                                   mode=name,trace=name in trace)
    return result


def observed_set(db,e,out,period,lag=10):
    span=db.span(*SPANS[period])
    inside,z=observed(e,out,span,lag)
    return span,inside&z.fill
