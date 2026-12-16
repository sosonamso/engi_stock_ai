"""Which of two feasible entries to use? Only earlier observations may vote."""
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...shortlist import prepare
from ...evaluate import emit
from ..ledger import compare
from ..statistics import period
from ..opportunity import labels
from ..router import annual,design
from .execution import plan,recovery_arms,source,rise,bundle
from .friction import PERIODS


def mature(t,reward,days,width,min_days=20):
    """Each day one vote. Do not learn from an early winner before its
    20-day cohort would have matured. A score is available at T close for
    observations dated [T-HOLD-width, T-HOLD)."""
    n=np.bincount(t,minlength=days)
    v=np.bincount(t,weights=reward,minlength=days)
    vote=v/np.maximum(n,1)
    valid=n>0
    last=np.maximum(np.arange(days)-HOLD,0)
    first=np.maximum(last-width,0)
    def sums(a):
        total=np.r_[0.,np.cumsum(a)]
        return total[last]-total[first]
    count=sums(valid)
    return np.where(count>=min_days,sums(vote)/np.maximum(count,1),0.)


def history_features(db,t):
    panel=np.zeros((db.days,6))
    for j in np.unique(t):
        a=db.x[db.sl(j)]
        panel[j]=np.r_[np.median(a[:,[0,1,2,32]],axis=0),np.std(a[:,0]),np.mean(a[:,0]>=.04)]
    b=db.breadth
    cols=[panel[t],b[t],b[t]-b[t-5],b[t]-b[t-20],b[t,0]-b[t,1]]
    return np.column_stack(cols)


def prior_model(db,a,top,y,z):
    ix=a.ix
    t=db.t[ix]
    d=z.gain-y.gain
    # Estimate the two additive components separately. Missed trade
    # outcomes enter only as a (purged) training label.
    saved=np.where(~z.fill,-y.gain,0.)
    premium=d-saved
    target=np.column_stack((saved,premium,d))
    m=history_features(db,t)
    features=design(db,ix,top)['simple']
    features=features[:,[0,1,6,7,8,9,10,11,12,13]]
    byday=np.repeat(features.reshape(-1,10,features.shape[-1]).mean(1),10,axis=0)
    rel=features-byday
    x={'market':m,'within':rel,'pooled':np.column_stack([m,rel,m[:,[7]]*rel])}
    q,checks=annual(db,t,x,target)
    for row in checks:emit('rsPurge',**row)
    out={}
    for k,v in q.items():
        good=np.isfinite(v).all(1)
        np.testing.assert_allclose(v[good,0]+v[good,1],v[good,2],atol=1.e-10)
        out[k]=v[:,2]>0
        for label in ('prior','test','since'):
            start,last=period(db,label)
            ix0=(t>=start)&(t+HOLD<=last)
            assert good[ix0].all()
            for j,name in enumerate(('avoided','premium','total')):
                predicted=v[ix0,j]
                observed=target[ix0,j]
                z0=predicted>0
                emit('rsPredictRoute',mode=k,component=name,period=label,
                     n=ix0.sum(),actual=100*observed.mean(),estimate=100*predicted.mean(),
                     corr=np.corrcoef(predicted,observed)[0,1],
                     rmse=100*np.sqrt(np.mean((observed-predicted)**2)),
                     zero=100*np.sqrt(np.mean(observed**2)),switch=100*z0.mean(),
                     above=100*observed[z0].mean() if z0.sum()>=10 else None,
                     below=100*observed[~z0].mean() if (~z0).sum()>=10 else None)
    return out


def choices(db,a,top):
    opening=labels(db,a.opening,a.ix)
    z=source(a,rise(a))
    conditional=labels(db,z,a.ix)
    t=db.t[a.ix]
    paid=conditional.gain-opening.gain
    # Every B-eligible day has exactly 10 prior offers.
    assert (np.unique(t,return_counts=True)[1]==10).all()
    rules={}
    for width in (63,126,252):
        vote=mature(t,paid,db.days,width)
        rules['track'+str(width)]=vote[t]>0
    long=db.breadth[t,1]
    short=db.breadth[t,0]
    rules.update(trend=long<.50,weak=short<.60,slope=short<long,
                 trendVote=(long<.50)&rules['track126'])
    models=prior_model(db,a,top,opening,conditional)
    rules.update(models)
    for p in ('all','prior','test','since',('20260101','20261214')):
        for name,order in rules.items():
            if name in models and p=='all':continue
            l,h=period(db,p)
            sel=(t>=l)&(t+HOLD<=h)
            diff=paid[sel]
            active=order[sel]
            r=opening.gain[sel]
            days=t[sel]
            votes=np.unique(days)
            left=conditional.fill[sel]
            score=r+active*diff
            boost=np.where(active,diff,0.)
            def group(on):
                use=(active==on)
                part=use&~left
                return dict(n=use.sum(),missed=part.sum(),
                    delta=100*diff[use].mean() if use.sum()>=10 else None,
                    skipped=100*r[part].mean() if part.sum()>=10 else None)
            emit('rsBefore',mode=name,period=p,n=sel.sum(),days=len(votes),
                 proportion=100*active.mean(),open=100*r.mean(),rise=100*(r+diff).mean(),
                 score=100*score.mean(),vsOpen=100*boost.mean(),vsRise=100*(boost-diff).mean(),
                 take=group(True),leave=group(False))
    return rules,set(models)


def study(db):
    top=prepare(db)
    rules,models=choices(db,plan(db,top,'regular'),top)
    for tag,arm in recovery_arms(db).items():
        a=plan(db,top,tag)
        live=source(a,rise(a))
        assert sum(map(len,live.queue))==len(a.ix)
        book=dict(B=a.opening,live=live,one=source(a,a.base,'mark','none'))
        for name,active in rules.items():
            book[name]=replace(live,auction=~active)
        # Order admission uses the exact same precommitted choice across costs.
        basic={k:v for k,v in book.items() if k not in models}
        for key,items,periods in [('priorInfo',basic,PERIODS),
                                  ('forecast',book,('prior','test','since','follow'))]:
            t=bundle(items,replace(arm,daily=2))
            t.update({k+'Solo':[v] for k,v in items.items() if k in ('B','live','track126','trend','market')})
            pairs=[(k,'live') for k in items if k not in ('B','live')]
            pairs+=[(name+'Solo','BSolo') for name in ('live','track126','trend')]
            compare(db,t,periods,key,group=tag,control='B',pairs=pairs,
                    curve=('B','live','track126','trend','market'))
