"""Separate sensitivity to broken histories, cash lock-up and ordinary costs."""
from dataclasses import replace
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..statistics import period
from ..breadth import NORMAL,HARD
from ..outcome import play
from .execution import plan,recovery_arms
from .contest_books import modes,account
from .marketedge import ERAS
from .break_data import load
from .break_lot import Guard

MODES={'B':'standard','standard':'standard','touch':'touch','zoneWait':'zoneWait','liquidOpen':'liquidOpen'}
TIME=('all','hist','pre','main','recent','y26')
CUTS=(0.,.3,.5,1.)


def adapt(src,cut):
    f=src.classic
    return replace(src,classic=replace(f,costs=replace(f.costs,cut=cut)))


def stats(db,r):
    m=r.metrics()
    fields='n cagr dd total sharpe exposure win avg break worstday worst end'
    events=[q for q in r.trades if db.allowed[db.t[q.ix]] and q.reason=='break']
    return dict(**{k:m[k] for k in fields.split()},interrupted=len(events),
       affected=len(set(db.sid[q.ix] for q in events)),
       net=sum(q.proceeds-q.cost for q in events)/1.e6 if len(events)>=10 else None,
       capital=sum(q.cost for q in events)/1.e6 if len(events)>=10 else None)


def alterations(lb,hb,lt,ht):
    charge=((hb-lb)+(ht-lt))*.5
    loss=((lt-lb)+(ht-hb))*.5
    assert abs(charge+loss-ht+lb)<.00001
    return dict(ordinary=charge,loss=loss,total=ht-lb,interaction=ht-lt-hb+lb)


def manual(db,top,data):
    observed={}
    for tag,raw in recovery_arms(db).items():
        original=modes(plan(db,top,tag))
        terms=NORMAL if tag=='regular' else HARD
        for cut in CUTS:
            arm=replace(raw,daily=2,y=play(db,raw.y.start,replace(terms,haircut=cut)))
            empty=replace(arm,queue=[[] for _ in arm.queue])
            for k,route in MODES.items():
                src,flag=original[route]
                s=adapt(src,cut)
                add=arm if k!='B' else empty
                for p in TIME:
                    span=period(db,ERAS[p])
                    args=(route,span)
                    q=account(db,{route:(s,flag)},add,*args)
                    summary=stats(db,q)
                    meta=dict(group=tag,period=p,mode=k,loss=cut)
                    observed[k,p,tag,cut]=summary
                    err=None
                    if cut==terms.haircut:
                        r=account(db,original,replace(raw,daily=2) if k!='B' else empty,*args)
                        err=np.max(np.abs(q.nav-r.nav))
                        assert err<.02
                    emit('rsBreakBook',**meta,**summary,audit=err)
                    if cut not in (.3,1.) or p not in ('all','main','pre') or k=='liquidOpen':continue
                    for method in ('locked','strict','wide'):
                        guard=Guard(s,data,method,cut)
                        special=replace(s,on_fill=guard.create)
                        u=account(db,{route:(special,flag)},add,*args)
                        if method=='locked' and summary['interrupted']==0:
                            np.testing.assert_allclose(q.nav,u.nav,atol=.01)
                        emit('rsBreakLock',**meta,rule=method,record=guard.summary(),**stats(db,u))
    for k in MODES:
        for p in TIME:
            for m in ('cagr','dd','total'):
                a=[observed[k,p,tag,cut][m] for cut in (.30,1.) for tag in ('regular','hard')]
                emit('rsBreakChange',mode=k,period=p,metric=m,**alterations(*a))


def study(db):
    manual(db,prepare(db),load(db))
