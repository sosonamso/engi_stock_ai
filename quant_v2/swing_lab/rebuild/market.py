"""Estimate time-varying opportunity at close with no fitted stock rank as input."""
import numpy as np

from ..data import HOLD
from ..evaluate import emit
from ..stages import low_atr
from .book import Strategy
from .common import allow, audit, development, states, top, train, truncate
from .regimes import policy


def panel(db):
    """The response is the average opportunity across that day's eligible universe.
    Apply the 20-day label embargo before estimating the annual timing model.
    """
    climate=np.zeros((db.days,15))
    y=np.full((db.days,3),np.nan)
    for t in range(db.days):
        sl=db.sl(t)
        x=db.x[sl]
        if len(x)<80:continue
        r=x[:,0]
        net=db.net[sl]
        net=net[np.isfinite(net)]
        if len(net)>=80:
            y[t]=[np.clip(net,-.15,.15).mean(),(net>0).mean(),-(net<-.08).mean()]
        climate[t]=[(r>0).mean(),r.clip(-.12,.12).mean(),(r<-.05).mean(),(r>.05).mean(),
                    np.median(x[:,32]),x[:,39].mean(),(x[:,24]>-.05).mean(),
                    (x[:,25]<.05).mean(),np.std(r),np.median(x[:,40]),np.median(x[:,37]),
                    np.median(x[:,38]),(x[:,2]>0).mean(),
                    (x[:,5]>0).mean(),np.median(x[:,31])]
    b=states(db)
    fast,slow=b['fast'],b['slow']
    baseline=np.column_stack([fast,slow,fast-slow,b['move'],b['delta'],b['low'],
                              b['high'],fast-b['low'],fast-b['high'],(fast-.5)*(slow-.5)])
    def trailing(m,n):
        sums=np.vstack([np.zeros(m.shape[1]),m.cumsum(0)])
        return (sums[1:]-sums[np.maximum(np.arange(len(m))+1-n,0)])/n
    mid=trailing(climate,5)
    long=trailing(climate,20)
    return baseline,np.column_stack([climate,mid,long]),y


def forecasts(db):
    b,more,y=panel(db)
    out={name:np.zeros(db.days) for name in ['breadth','extended','neighbors','consensus']}
    for year in range(db.first,db.year.max()+1):
        test=np.flatnonzero(db.year==year)
        valid=(db.year>=2011)&(np.arange(db.days)+HOLD<test.min())&np.isfinite(y).all(1)
        assert np.flatnonzero(valid).max()+HOLD < test.min()
        weights=2**(-(year-1-db.year[valid])/4.)
        scaled=(y[valid]-np.average(y[valid],axis=0,weights=weights))/np.maximum(y[valid].std(0),1.e-6)
        target=scaled@np.array([.6,.2,.2])
        def design(m):
            return np.clip((m-m[valid].mean(0))/np.maximum(m[valid].std(0),1e-6),-3,3)
        base=design(b)
        rest=design(more)
        plans={'breadth':np.column_stack([base,base**2]),
               'extended':np.column_stack([base,base**2,rest,rest**2])}
        for label,v in plans.items():
            v=v-v[valid].mean(0)
            x=v[valid]
            penalty=.7*weights.sum()
            coef=np.linalg.solve(x.T@(weights[:,None]*x)+penalty*np.eye(x.shape[1]), x.T@(weights*target))
            raw=v@coef
            out[label][test]=(raw[test]-raw[valid].mean())/max(1.e-6,raw[valid].std())
        # Fixed radial decay instead of fitting a neighbor count to future data.
        z=np.column_stack((base,rest*.45))
        a=z[test]
        h=z[valid]
        d=(a*a).sum(1)[:,None]+(h*h).sum(1)[None,:]-2*a@h.T
        w=np.exp(-(d-d.min(1,keepdims=True))/12.)*weights
        out['neighbors'][test]=(w@target)/w.sum(1)
        out['consensus'][test]=np.mean([out[k][test] for k in ('breadth','extended','neighbors')],axis=0)
    assert all(np.isfinite(v).all() for v in out.values())
    return out,y


def study(db):
    truncate(db)
    scores=train(db)
    audit(db)
    preds,y=forecasts(db)
    for key,value in preds.items():
        for year in range(2016,2024):
            use=(db.year==year)&np.isfinite(y[:,0])
            s=np.corrcoef(value[use],y[use,0])[0,1]
            emit('rForecast',key=key,year=year,r=s,n=use.sum())
    for source,z in scores.items():
        wide=top(db,z)
        safe=low_atr(db,wide)
        for key,value in preds.items():
            q=value
            yes=db.allowed
            choices={}
            for cut in (0.,.4,.8):
                c=str(cut)
                ok=q>=cut
                choices['filter'+c]=Strategy(allow(safe,yes&ok))
                choices['alone'+c]=Strategy(allow(safe,ok))
                choices['add'+c]=Strategy(allow(wide,yes|ok))
                choices['switch'+c]=Strategy(allow(safe,(yes&(q>-.4))|ok))
            choices['sizing']=Strategy(allow(safe,yes|(q>.8)),
                                       cap=lambda i,v=q:.1 if v[db.t[i]]>0 else .05)
            choices['brake']=Strategy(allow(wide,yes),policy=policy(reduce=q<-.8))
            choices['cold']=Strategy(allow(wide,q<-.4))
            development(db,'climate_'+source+'_'+key,choices)
    from .recovery import recovery
    recovery(db,scores)
