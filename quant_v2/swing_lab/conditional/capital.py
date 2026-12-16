"""Separate cash size, activation date and inherited seats in the capped screen.

Diagnostics after looking at historical accounts. Never choose an order using
the size, direction, or returns of a later time window.
"""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..shortlist import prepare
from ..rebuild.book import TESTS
from .features import features
from .breadth import market
from .combination import recovery
from .display import portfolio
from .ledger import simulate
from .statistics import period

M=1_000_000.
BASE=100*M
SAMPLES={'since':('20200101','20261214'),'pre':('20230101','20261214'),
         'test':('20240101','20261214'),'recent':('20241201','20261130'),
         'jan25':('20250101','20261214'),'jan26':('20260101','20261214')}


def cut(r,a,b):
    """Equity from close before day a through close of b. Includes a's P&L."""
    if not r.t0<=a<=b<=r.last:raise ValueError('outside account')
    raw=r.nav[a-r.t0:b-r.t0+2]
    x=raw/raw[0]
    assert len(x)==b-a+2
    return dict(start=raw[0]/M,total=100*(x[-1]-1),
                dd=100*(x/np.maximum.accumulate(x)-1).min(),
                exposure=100*r.exposure[a-r.t0:b-r.t0+1].mean())


def bridge(db,sources,full,a,b):
    """All scenarios prepared strictly at the prior close. No transfer fees.
    A cash reset is hypothetical; inherited assets are not actually sold.
    """
    if not full.t0<a<=b<=full.last:raise ValueError('no prior close')
    capital=full.nav[a-full.t0]
    def launch(first,value):
        return cut(simulate(db,sources,(first,full.last),capital=value),a,b)
    table=dict(fresh=launch(a,BASE),own=launch(a,capital),
               armed=launch(a-1,capital),carry=cut(full,a,b))
    value=[z['total'] for z in table.values()]
    effects=np.diff(value)
    assert abs(sum(effects)-(value[-1]-value[0]))<1.e-8
    for k in ('own','armed','carry'):
        assert abs(table[k]['start']-capital/M)<.00001
    return dict(**table,capital=effects[0],permission=effects[1],seats=effects[2])


def replays(db,sources,span,k,style):
    full=simulate(db,sources,span)
    scaled=dict(mode=k,group=style)
    for window,ends in SAMPLES.items():
        a,b=period(db,ends)
        emit('rsCarry',**scaled,period=window,**bridge(db,sources,full,a,b))
    for window in ('all','test','recent','jan26'):
        start,b=period(db,SAMPLES.get(window,window))
        for value in (10,30,100,200,300,500,1000):
            for participation in ((.001,.0025,.005,.01,0.) if value in (100,300) else (.005,)):
                r=simulate(db,sources,(start,span[1]),capital=M*value,participation=participation)
                if start==span[0] and value==100 and participation==.005:
                    np.testing.assert_array_equal(full.nav,r.nav)
                emit('rsScale',**scaled,period=window,participation=participation,
                     **cut(r,start,b))
    if k not in ('B','onePlus'):return
    # Start each month separately in cash. Every 12-month interval of the
    # continuous series is marked at month-end, with identical valuation
    # convention in the restart. The incomplete last month is excluded.
    dates=np.array([q[:6] for q in db.dates])
    months,first=np.unique(dates,return_index=True)
    for j,label in enumerate(months):
        if not '201601'<=label<='202512':continue
        a,b=first[j],first[j+12]-1
        fresh=simulate(db,sources,(a,min(b+1,full.last)))
        assert fresh.last>b
        e=cut(fresh,a,b)
        h=cut(full,a,b)
        emit('rsReset',**scaled,month=str(label),fresh=e['total'],carry=h['total'],
             freshDD=e['dd'],carryDD=h['dd'])


def study(db):
    rows=prepare(db)
    f=features(db)
    v=market(db,f,f.rsi5)
    ix=np.flatnonzero(f.only&f.rsi5)
    span=period(db,'all')
    for tag,terms in [('regular',TESTS['strict']),('hard',TESTS['capped'])]:
        arm=recovery(db,f,v,ix,tag)['ten']
        books=portfolio(db,rows,terms,arm)
        books['rsi2']=[books['one'][0],replace(arm,daily=2)]
        for k in ('B','one','BPlus','onePlus','touchPlus','rsi2'):
            replays(db,books[k],span,k,tag)
