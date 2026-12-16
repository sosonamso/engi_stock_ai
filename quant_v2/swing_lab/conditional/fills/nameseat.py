"""Prior positions, submission counts and order priority versus raw ranks."""
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...shortlist import prepare
from ...evaluate import emit
from ...rebuild.validation import circular_sum
from ..statistics import period
from .execution import plan,recovery_arms
from .hold_trials import tables
from .name_match import rotations
from .marketedge import ERAS
from .seat_account import cells,context,sums,bridge,paired,differences,profile

CLOCK=('all','pre','main','recent','hist','y26')
CHOICES=('B','second','third','path','sticky','all50')
REPS=4000


def attach(z,horizon=HOLD):
    rows=len(z.active)-horizon+1
    if rows<1:raise ValueError('cutoff')
    v=context(z)
    a=sums(v,rows)
    return v,a


def distribution(u,point):
    lo,hi=np.percentile(u,[2.5,97.5],axis=0)
    sd=u.std(axis=0,ddof=1)
    dist=np.abs(u-point)/np.where(sd>1.e-9,sd,np.inf)
    cut=np.quantile(dist.max(axis=1),.95)
    return dict(reps=len(u),low=lo,high=hi,band=cut*sd)


def summary(meta,v,a,z):
    avg,diff=bridge(a.sum(0))
    r=z.ledger
    m=r.metrics()
    n,total,submitted,dy,free,orders,bought,cost,earned=a.sum(0)
    assert abs(avg[0]+diff.sum()-avg[-1])<1.e-8
    assert np.isfinite(avg).all()
    emit('rsSeatBook',**meta,stages=avg,parts=diff,dates=n,offers=10*n,count=submitted,
        fills=bought,purchased=cost/1.e6,net=earned/1.e8,
        allCount=r.offered,allFills=m['n'],allAvg=m['avg'],allWin=m['win'],
        cagr=m['cagr'],dd=m['dd'],total=m['total'],audit=z.error)
    u=circular_sum(a,60,REPS,221+len(a))
    u=u[(u[:,7]>0)&(u[:,2]>0)]
    if len(u)<REPS*.90:return
    _,y=bridge(u)
    emit('rsSeatBand',**meta,**distribution(y,diff))
    if meta['group']=='regular' and meta['route']=='solo':profile(v,len(a),meta)


def experiment(db,tag,c,arm,spans):
    no=replace(arm,queue=[[]for _ in arm.queue])
    totals={}
    for k in CHOICES:
        s=tables(plan(db,c.queues[k],tag))['B']
        for p,span in spans.items():
            for route,extra in [('solo',no),('combo',arm)]:
                z=cells(db,s,extra,span)
                v,a=attach(z)
                meta=dict(mode=k,route=route,group=tag,period=p)
                assert a[0,0]==v.active[0]
                summary(meta,v,a,z)
                key=(route,p)
                if k=='B':totals[key]=a
                else:
                    w=paired(totals[key],a)
                    effect=differences(w.sum(0))
                    samples=circular_sum(w,60,REPS,221+len(w))
                    valid=(samples[:,7]>0)&(samples[:,16]>0)
                    detail={}
                    if valid.mean()>.90:
                        draws=differences(samples[valid])
                        detail=distribution(draws,effect)
                    emit('rsSeatCross',**meta,reference='B',change=effect,**detail)


def study(db):
    top=prepare(db)
    c=rotations(db,top)
    for tag,raw in recovery_arms(db).items():
        spans={p:period(db,ERAS[p]) for p in CLOCK if tag=='regular' or p in ('all','pre','main','recent')}
        experiment(db,tag,c,replace(raw,daily=2),spans)
