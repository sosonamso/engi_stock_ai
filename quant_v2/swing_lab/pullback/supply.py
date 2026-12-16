"""Paired increments from investor data. No same-close observations."""
import numpy as np

from ..evaluate import emit
from ..rebuild.validation import circular_sum
from .metrics import auc
from .model import logit, sigmoid


def residual(x, y, p, test, initial):
    """Offset logistic correction. Same old price probability in both arms.
    Penalize investor slopes, leave the intercept unpenalized. Fixed shrinkage.
    """
    a = np.column_stack([np.ones(len(x)),x])
    offset = logit(p)
    ridge = np.r_[1.e-6,np.full(x.shape[1],max(25.,len(x)*.035))]
    beta = np.zeros(a.shape[1])
    for _ in range(16):
        pred = sigmoid(offset+a@beta)
        step = np.linalg.solve(a.T@((pred*(1-pred))[:,None]*a)+np.diag(ridge),
                               a.T@(pred-y)+beta*ridge)
        beta -= np.clip(step,-.75,.75)
        if np.max(np.abs(step))<1.e-8:
            break
    return sigmoid(logit(initial)+beta[0]+test@beta[1:])


def correction(db,e,outcome,eligible,prob,flow,known,days,tag):
    """Investor features unavailable -> unmodified price model in both arms."""
    baseline = prob.copy()
    added = prob.copy()
    dates = db.year[e.t]
    use = known & np.isfinite(prob) & (dates>=2023)
    for year in (2024,2025,2026):
        start,_ = db.span(year,year)
        tr = use & eligible & (e.t+days<start)
        te = use & (dates==year)
        assert tr.sum()>=60 and te.any()
        for x,a in [(flow[:,:0],baseline),(flow,added)]:
            a[te] = residual(x[tr],outcome[tr],prob[tr],x[te],prob[te])
        emit('sxFlowFold',group=tag,year=year,n=tr.sum(),known=te.sum(),all=(dates==year).sum())
    return baseline,added


def compare(db,e,y,eligible,prob,flow,known,days,tag):
    base,extra = correction(db,e,y,eligible,prob,flow,known,days,tag)
    for period,span in [('test',(2024,2026)),('2024',(2024,2024)),('2025',(2025,2025)),('2026',(2026,2026))]:
        a,b = db.span(*span)
        filled = (e.t>=a)&(e.t<=b)&eligible&np.isfinite(prob)
        use = filled & known
        truth = y[use].astype(float)
        costs = np.stack([(truth-v[use])**2 for v in (base,extra)],axis=1)
        z = np.zeros((b-a+1,2))
        np.add.at(z,e.t[use]-a,np.column_stack([np.ones(len(costs)),costs[:,1]-costs[:,0]]))
        draw = circular_sum(z,20,5000,72031+a)
        delta = draw[:,1]/np.maximum(draw[:,0],1.)
        emit('sxFlow',group=tag,period=period,filled=filled.sum(),known=use.sum(),
             auc=[auc(truth,p[use]) for p in (base,extra)],brier=costs.mean(0),
             diffCI=np.percentile(delta,[2.5,97.5]))
    return base,extra


def pullbacks(db,z,valid):
    from .walk import walk
    from .metrics import describe, blocks
    r = walk(db,'flow',controls=False)
    e, o = r.e,r.out
    known = valid[e.ix]
    base,extra = compare(db,e,o.hit,o.fill,r.prob['joint'][:,0],z[e.ix],known,10,'dip')
    a,b = db.span(2024,2026)
    sample = (e.t>=a)&(e.t<=b)
    selections = {'all':sample,'covered':sample&known,'unknown':sample&~known,
                  'p55':sample&(base>=.55),'flow55':sample&(extra>=.55),
                  'q90':sample&(r.raw['joint'][:,0]>=r.limits[:,2])}
    for name,v in selections.items():
        emit('sxPull',mode=name,**describe(o,v),**blocks(e,o,v,(a,b),20))
    # Exact equal-day quotas. Rank only forecastable events, including unknown
    # future fills. The control and augmented score see the same coverage.
    days = np.unique(e.t[sample&known])
    bank = {}
    for key,score in [('base',base),('flow',extra)]:
        pick = np.zeros(len(e),bool)
        for t in days:
            ids = np.flatnonzero(known&(e.t==t))
            if len(ids)>=3:
                pick[ids[np.argmax(score[ids])]] = True
        bank[key] = pick
        emit('sxPull',mode=key+'Top',**describe(o,pick),**blocks(e,o,pick,(a,b),20))
    paired = np.zeros((b-a+1,5))
    for key,j in [('base',0),('flow',1)]:
        idx = np.flatnonzero(bank[key])
        paired[e.t[idx]-a,0] = 1.
        paired[e.t[idx]-a,1+j] = o.hit[idx]
        paired[e.t[idx]-a,3+j] = np.nan_to_num(o.net[idx])
    draw = circular_sum(paired,20,5000,1238)
    d = (draw[:,[2,4]]-draw[:,[1,3]])*100/np.maximum(1.,draw[:,:1])
    actual = paired.sum(0)
    emit('sxPullPair',n=actual[0],changed=(bank['base']&~bank['flow']).sum(),
         lift=(actual[[2,4]]-actual[[1,3]])*100/actual[0],ci=np.percentile(d,[2.5,97.5],axis=0))
