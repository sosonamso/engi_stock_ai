"""Aggregate-only model assessment. All selective decisions precede execution."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..rebuild.validation import circular_sum
from .metrics import auc, describe, blocks
from .outcomes import play, PRIMARY
from .walk import walk

WINDOWS = dict(dev=(2019,2023), whole=(2019,2026), recent=(2022,2026), test=(2024,2026))
STRESS = dict(
    stop3=replace(PRIMARY,stop=.03), stop5=replace(PRIMARY,stop=.05),
    stop6=replace(PRIMARY,stop=.06), stop8=replace(PRIMARY,stop=.08),
    sixThree=replace(PRIMARY,gain=.06,stop=.03),
    tp6=replace(PRIMARY,gain=.06), tp10=replace(PRIMARY,gain=.10),
    fix8=replace(PRIMARY,reclaim=False), peak=replace(PRIMARY,gain=0.),
    close=replace(PRIMARY,close_stop=True), h5=replace(PRIMARY,days=5),
    h15=replace(PRIMARY,days=15), h20=replace(PRIMARY,days=20),
    hard=replace(PRIMARY,slip=.002,through=.002,extra_stop=.002,cut=1.),
    loose=replace(PRIMARY,slip=.0005,through=0.),
    optimistic=replace(PRIMARY,best_order=True),
    stressLow=replace(PRIMARY,worst_bar=True), late=replace(PRIMARY,lag=2),
    cap0=replace(PRIMARY,cap=0.), cap5=replace(PRIMARY,cap=.05))


def masks(db,r):
    x = r.x[:,69:]
    p, raw = r.prob['joint'],r.raw['joint'][:,0]
    use = np.isfinite(raw)
    q = r.limits
    dry = x[:,6] < np.log(.6)
    bull = db.allowed[r.e.t]
    return dict(all=use, dry=use & dry, rising=use & bull, weak=use & ~bull,
                strong=use & dry & (x[:,3]>.6) & bull, low=use & (raw<q[:,0]),
                q75=raw>=q[:,1], q90=raw>=q[:,2], q95=raw>=q[:,3], q99=raw>=q[:,4],
                p35=p[:,0]>=.35, p40=p[:,0]>=.40, p45=p[:,0]>=.45,
                p50=p[:,0]>=.50, p55=p[:,0]>=.55, safe=p[:,1]<.45,
                win55=p[:,2]>=.55, peak55=p[:,3]>=.55,
                fixed55=r.frozen[:,0]>=.55, fixed90=r.frozen[:,0]>=r.freeze_limits[2])


def modelstats(r, mask, key, j=0):
    p = (r.frozen if key=='frozen' else r.prob[key])[:,j]
    ok = mask & np.isfinite(p) & r.out.fill
    pred, y = p[ok], r.y[ok,j].astype(float)
    if not len(pred):
        return dict(n=0)
    ref = r.prob['mean'][ok,j]
    brier = ((pred-y)**2).mean()
    avg = ((ref-y)**2).mean()
    return dict(n=len(pred),brier=brier,skill=1-brier/avg,auc=auc(y,pred),
                meanP=100*pred.mean(),actual=100*y.mean(),maxP=100*pred.max(),
                q=np.percentile(pred,[1,10,50,90,99])*100,
                n55=(pred>=.55).sum(),logloss=-np.where(y>0,np.log(np.maximum(pred,1e-9)),
                                                      np.log(np.maximum(1-pred,1e-9))).mean())


def match(r, group, mask, span, block):
    """Match within date: random same-sized draws from all eligible fills.
    Compare both hit probability and net expectancy, at the event level.
    Also separate dates with at least one other filled candidate.
    """
    left, right = span
    ii = mask & r.out.fill
    n = right+1-left
    z = np.zeros((n,6))
    np.add.at(z,r.e.t[ii]-left,np.column_stack([
        np.ones(ii.sum()), r.out.hit[ii], r.out.net[ii],group[ii],
        group[ii]*r.out.hit[ii], group[ii]*r.out.net[ii]]))
    denom = np.maximum(z[:,0],1.)
    enough = z[:,0]>z[:,3]
    daily = np.column_stack([z[:,3],z[:,4]-z[:,3]*z[:,1]/denom,z[:,5]-z[:,3]*z[:,2]/denom])
    total = daily.sum(0)
    if not total[0]:
        return dict(n=0)
    sim = circular_sum(daily,block,4000,77055+left+block)
    ok = sim[:,0]>0
    bounds = np.percentile(sim[ok,1:]/sim[ok,:1]*100,[2.5,97.5],axis=0)
    return dict(n=total[0],choice=z[enough,3].sum(),days=(enough & (z[:,3]>0)).sum(),
                lift=100*total[1]/total[0],value=100*total[2]/total[0],
                liftCI=bounds[:,0],valueCI=bounds[:,1])


def report(db,r,tag,short=False):
    e = r.e
    picks = masks(db,r)
    p = r.prob['joint'][:,0]
    years = {str(y):(y,y) for y in range(2019,2027)}
    for period, span0 in {**WINDOWS, **years}.items():
        if short and period not in ('whole','test','dev'):
            continue
        span = db.span(*span0)
        window = (e.t>=span[0]) & (e.t<=span[1])
        test = period=='test'
        keys = list(r.prob) + (['frozen'] if test else [])
        if period not in WINDOWS:
            keys = ['joint']
        for key in keys:
            for j in (range(4) if key=='joint' and period in WINDOWS else [0]):
                emit('pbScore',group=tag,period=period,mode=key,head=j,**modelstats(r,window,key,j))
        for name, pick in picks.items():
            if name.startswith('fixed') and not test:
                continue
            if period not in WINDOWS and name not in ('all','q90','p55'):
                continue
            use = pick & window
            filled = use & r.out.fill
            ci = {}
            if period in WINDOWS and name in ('all','q90','q95','p55','fixed90','p40','p35','win55'):
                ci = blocks(e,r.out,use,span,20)
                if test or period=='whole':
                    extra = blocks(e,r.out,use,span,60)
                    ci.update({k+'60':v for k,v in extra.items()})
            raw = describe(r.out,use)
            actual = p if not name.startswith('fixed') else r.frozen[:,0]
            emit('pbGroup',group=tag,period=period,mode=name,
                 pred=100*actual[filled].mean() if filled.any() else None,**raw,**ci)
            if period in ('test','whole','dev') and name in ('p55','q90','q95','p40','fixed90'):
                emit('pbMatch',group=tag,period=period,mode=name,**match(r,pick,window,span,20))
        if period in ('test','whole','dev'):
            for a,b in zip([0,.15,.2,.25,.3,.35,.4,.45,.5,.55],[.15,.2,.25,.3,.35,.4,.45,.5,.55,1.01]):
                pick = window & (p>=a) & (p<b)
                v = pick & r.out.fill
                emit('pbBucket',group=tag,period=period,lo=a,hi=b,
                     pred=100*p[v].mean() if v.any() else None,**describe(r.out,pick))
    if short:
        return
    for case,rule in STRESS.items():
        out = play(db,e,rule)
        for period in ('test','whole'):
            a,b = db.span(*WINDOWS[period])
            window = (e.t>=a) & (e.t<=b)
            for name in ('all','q90','p55'):
                emit('pbRule',group=tag,period=period,mode=name,case=case,
                     **describe(out,picks[name]&window))
    for period in ('dev','test'):
        a,b = db.span(*WINDOWS[period])
        t = e.t
        window = (t>=a)&(t<=b)
        regime = db.breadth[t] >= .5
        for label,g in [('bull',regime[:,0] & regime[:,1]),
                        ('rebound',regime[:,0] & ~regime[:,1]),
                        ('cool',~regime[:,0] & regime[:,1]),
                        ('bear',~regime[:,0] & ~regime[:,1]),
                        ('panic',db.breadth[t,0]<.2),
                        ('early',t-e.day<=3), ('late',t-e.day>=6),
                        ('thin',db.x[e.ix,32]<.035),('wide',db.x[e.ix,32]>.055),
                        ('short',r.x[:,71]>-.06),('large',r.x[:,71]<=-.08),
                        ('dry',r.x[:,75]<np.log(.6)),('heavy',r.x[:,75]>=0)]:
            for name in ('all','q90'):
                emit('pbRegime',group=tag,period=period,mode=name,case=label,
                     **describe(r.out,g&window&picks[name]))


def study(db,kind):
    opts = dict(seeds=(10711,53291),shift=211009) if kind=='fresh' else {}
    fit = walk(db,kind,**opts)
    report(db,fit,kind,short=kind=='fresh')
    if kind != 'confirm':
        from .book import comparison
        comparison(db,fit,kind)
