"""Public fund cash flows on the delayed-opening baseline. No stock payouts assumed."""
from dataclasses import replace
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..statistics import period
from .execution import plan,recovery_arms
from .contest_books import modes
from .contest import bands
from .fast import years
from .marketedge import ERAS
from .market_index import snapshot,annual_cash
from .fund_cash import targets,open_series,execute
from .fund_quotes import load
from .fund_rights import Payments,schedule
from .fundmirror import streams,CLOCK,REPS

CASES=dict(price=(.001,None),net=(.001,.154),gross=(.001,0.),
            noSlip=(0.,.154),halfSlip=(.0005,.154),hard=(.002,.154))
WATCH=('hold200','hold150','hold','gate','gate200','gate150','mirror','combo','zone')
MATCH=[('B',k) for k in WATCH[:7]]+[('standard','combo'),('zoneWait','zone'),
           ('gate200','hold200'),('gate','hold')]


def shifts(x,w,dates,h):
    if len(dates)!=len(x)+1 or len(w)!=len(dates):raise ValueError('alignment')
    for y in (0,1,2,3):
        daily=annual_cash(dates,y/100.)
        benefit=w[:-1].sum(axis=1)*daily
        yield y,snapshot(x+benefit,h)


def inspect(db,series,spec,arm,p):
    span=period(db,ERAS[p])
    start,last=span
    dates=db.dates[start:last+1]
    h=years(db,span)
    raw,weights=streams(db,span,spec,arm)
    q=open_series(series[start-19:last+1])
    assert np.isfinite(q.c).all() and np.isfinite(q.o).all()
    orders=targets(db.allowed[start-19:last+1],*weights)
    rights,counts=schedule(dates)
    emit('rsCarrySource',period=p,counts=counts.ravel(),official=int(counts[:,0].sum()==counts[:,1].sum()))
    record=raw.copy()
    for (k,x),w in zip(raw.items(),weights):
        for y,s in shifts(x,w,dates,h):emit('rsCarryStock',period=p,mode=k,annual=y,**s)
    for k in WATCH:
        for name,(cost,tax) in CASES.items():
            pay=None if tax is None else Payments(rights,len(dates),tax)
            r=execute(q,orders[k],h,cost,payments=pay)
            emit('rsCarryBook',mode=k,period=p,group=name,**r.stats)
            if name=='net':record[k]=r.x
    for metric,d in bands(np.log1p(np.column_stack(list(record.values()))),list(record),MATCH,h,60,REPS):
        emit('rsCarryCI',metric=metric,period=p,**d)


def study(db):
    funds=load(db.dates)
    spec=modes(plan(db,prepare(db),'regular'))
    arm=replace(recovery_arms(db)['regular'],daily=2)
    for p in CLOCK:inspect(db,funds,spec,arm,p)
