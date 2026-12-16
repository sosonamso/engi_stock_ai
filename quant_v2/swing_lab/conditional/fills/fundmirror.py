"""Do earlier index comparisons survive a one-open delay and limited cash?"""
from dataclasses import replace
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..statistics import period
from .execution import plan,recovery_arms
from .contest_books import modes,account
from .contest import bands
from .fast import years
from .marketedge import ERAS
from .market_index import positions,rate,snapshot,months
from .fund_cash import targets,open_series,ideal,execute
from .fund_quotes import load

CLOCK=('all','hist','pre','main','recent','y26')
TESTS=dict(base=(.001,True),fees=(0.,True),hard=(.002,True),relaxed=(.001,False))
MATCH={'B':['hold','hold200','hold150','reserve','mirror','wider','gate','gate200','gate150','smooth'],
       'standard':['combo','B'],'zoneWait':['zone','standard','B'],
       'gate':['hold'],'gate200':['hold200'],'gate150':['hold150'],'smooth':['hold','gate']}
PAIRS=[(a,b) for a,seq in MATCH.items() for b in seq]
REPS=4000


def streams(db,span,spec,arm):
    no=replace(arm,queue=[[]for _ in arm.queue])
    paths=[]
    real={}
    for mode,route,s in [('B','standard',no),('standard','standard',arm),('zoneWait','zoneWait',arm)]:
        r=account(db,spec,s,route,span)
        w,err=positions(db,r,[spec[route][0],s])
        paths.append(w)
        real[mode]=r.series()[1:]
    return real,paths


def stages(w,q,name,period,h):
    """Unconstrained exchanges at the signal close or following open."""
    for mode,o,c in [('raw',q.o,q.c),('chart',q.ao,q.ac)]:
        prior=ideal(o,c,w,False)
        later=ideal(o,c,w,True)
        shift=np.diff(np.vstack([np.zeros(2),w[:-1]]),axis=0)
        gap=o[1:]/c[:-1]-1.
        # A positive value is an overnight move in the direction of the order.
        avoid=np.sum(gap*shift,axis=1)
        emit('rsFundLag',period=period,mode=name,quote=mode,
             same=rate(prior,h),after=rate(later,h),diff=rate(later,h)-rate(prior,h),
             dd=snapshot(later,h)['dd'],turn=abs(shift).sum()/h,
             overnight=100*avoid.sum()/h,changed=(abs(shift).sum(1)>0).sum())
    if name not in ('gate','gate150','gate200'):return
    active=w.sum(1)>0
    line=np.diff(np.r_[0,active[:-1].astype(int)])
    for sign in (1,-1):
        choose=line==sign
        if choose.sum()<10:continue
        side=np.sum((q.o[1:]/q.c[:-1]-1)*np.abs(shift),axis=1)[choose]
        emit('rsFundSwitch',period=period,mode=name,side='buy' if sign==1 else 'sell',
            count=len(side),average=100*side.mean(),median=100*np.median(side),positive=100*(side>0).mean())


def reopen(db,series,spec,arm,p):
    span=period(db,ERAS[p])
    start,last=span
    dates=db.dates[start:last+1]
    h=years(db,span)
    raw,weights=streams(db,span,spec,arm)
    view=series[start-19:last+1]
    if not np.isfinite(view).all():raise ValueError('prices')
    q=open_series(view)
    orders=targets(db.allowed[start-19:last+1],*weights)
    record=raw.copy()
    for name,x in raw.items():
        emit('rsFundActive',period=p,mode=name,**snapshot(x,h))
    for name,u in orders.items():
        stages(u[0],q,name,p,h)
        for group,(cost,cap) in TESTS.items():
            r=execute(q,u,h,cost,participation=cap)
            emit('rsFundBook',period=p,mode=name,group=group,**r.stats)
            if group=='base':record[name]=r.x
    for key,x in record.items():
        emit('rsFundPath',period=p,mode=key,path=months(x,dates))
    log=np.log1p(np.column_stack(list(record.values())))
    for metric,d in bands(log,list(record),PAIRS,h,60,REPS):
        emit('rsFundCI',metric=metric,period=p,**d)


def study(db):
    funds=load(db.dates)
    top=prepare(db)
    spec=modes(plan(db,top,'regular'))
    arm=replace(recovery_arms(db)['regular'],daily=2)
    for p in CLOCK:reopen(db,funds,spec,arm,p)
