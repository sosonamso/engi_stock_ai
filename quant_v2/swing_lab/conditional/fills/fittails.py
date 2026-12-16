"""Decompose training rewards without changing a single account exit rule."""
from dataclasses import replace
import numpy as np

from ...shortlist import prepare
from ...evaluate import emit
from ..statistics import period
from ..ledger import simulate
from .learn_compare import BASES,STAT,ERAS,RANGES
from .learn_fits import coefficients,accumulate,cutoff,select
from .learn_outcomes import archive,ENTRIES,clipped
from .execution import plan,recovery_arms
from .hold_trials import tables
from .deployment import capacity
from .payoff_contrasts import TRANSFORMS,MODELS,utility,resample

REPS=4000


def rankings(db,top,entry,target):
    y=target.net
    # The Raw suffix requests the all-days design only, without Gate/Seat duplications.
    labels={'B':db.utility,**{k+'Raw':utility(y,k)for k in TRANSFORMS}}
    np.testing.assert_allclose(labels['LHWRaw'],clipped(y),equal_nan=True)
    sums=accumulate(db,labels,np.zeros(db.days))
    ids=np.arange(250)
    seq={k:[[] for _ in top]for k in MODELS}
    for year in range(2016,int(db.year[-1])+1):
        start=int(np.searchsorted(db.year,year))
        coefs=[]
        seen=None
        for k,v in zip(MODELS,labels,strict=True):
            data,meta=cutoff(sums[v],year)
            end=meta.pop('end')
            assert db.year[end]<year and end<start
            if k!='B':
                if seen is None:seen=(meta,end)
                assert seen==(meta,end)
            w=coefficients(ids,data)
            if k=='B':
                assert np.max(np.abs(w-db.coefficients[year,'B']))<1.e-7
            coefs.append(w)
            emit('rsPayFit',entry=entry,mode=k,year=year,first=db.dates[start],
                 cutoff=db.dates[end],features=250,**meta)
        weights=np.column_stack(coefs)
        for t in np.flatnonzero((db.year==year)&db.allowed):
            row=select(db,t,weights)
            if row[0]!=list(top[t]):raise ValueError('benchmark mismatch')
            for k,l in zip(seq,row,strict=True):
                assert len(l)==len(set(l))==10
                seq[k][t]=l
    return seq


def profile(db,book):
    trades=book.trades
    if len(trades)<10:return {}
    ids=np.array([q.ix for q in trades])
    out=np.array([q.pnl for q in trades])
    stopped=np.array([q.reason=='stop' for q in trades])
    distance=db.stops[ids]
    lost=np.maximum(0.,-out-.07)
    won=np.maximum(0.,out-.15)
    neutral=100*out.mean()
    values={k:100*utility(out,k).mean()for k in TRANSFORMS}
    assert abs(neutral+100*lost.mean()-100*won.mean()-values['LH'])<1.e-8
    assert np.isfinite(out).all() and np.isfinite(distance).all()
    ans=dict(n=len(out),stopN=stopped.sum(),below7=(out<-.07).sum(),
        below12=(out<-.12).sum(),above15=(out>.15).sum(),
        atr=100*np.mean(db.x[ids,32].astype(float)),planned=100*distance.mean(),
        days=np.mean([t.end-t.day+1 for t in trades]),
        bottom=100*np.mean(np.sort(out)[:int(np.ceil(.05*len(out)))]) if len(out)>=200 else None,
        lifts=100*np.mean(lost),cuts=100*np.mean(won),scenarios=values)
    if stopped.sum()>=10:
        ans.update(stopPlanned=100*distance[stopped].mean(),stopNet=100*out[stopped].mean(),
            stopGap=100*(-out[stopped]-distance[stopped]).mean())
    return ans


def accounts(db,entry,seq,addon,spans):
    for group in ('regular','hard'):
        bank={}
        for key,rows in seq.items():
            src=tables(plan(db,rows,group))[entry]
            for case in BASES:
                if (case=='adverse')!=(group=='hard'):continue
                for p,span in spans.items():
                    arms=[src,addon] if case=='withR' else [src]
                    book=simulate(db,arms,span,participation=capacity(5 if case=='limited' else 0))
                    assert not book.checks['unresolved'] and book.checks['minCash']>-.01
                    m=book.metrics()
                    common=dict(mode=key,case=case,period=p,entry=entry)
                    emit('rsPayCash',**common,
                         r2=sum(not db.allowed[db.t[q.ix]] for q in book.trades),
                         **{f:m[f]for f in STAT})
                    if case in ('normal','limited'):
                        detail=profile(db,book)
                        if detail:emit('rsPayShape',**common,**detail)
                        if p in ('all','main','recent'):
                            bank.setdefault((case,p),{})[key]=book
        for (case,p),series in bank.items():
            assert tuple(series)==MODELS
            x=np.column_stack([np.diff(np.log(r.nav[1:]))for r in series.values()])
            for ci in resample(x,series['B'].length,reps=REPS):
                emit('rsPayCI',entry=entry,period=p,case=case,**ci)


def study(db):
    top=prepare(db)
    box=archive(db,top)
    spans={p:period(db,ERAS[p])for p in RANGES}
    addon=replace(recovery_arms(db)['regular'],daily=2)
    for entry in ENTRIES:
        seq=rankings(db,top,entry,box[entry])
        accounts(db,entry,seq,addon,spans)
