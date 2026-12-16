"""Stress conditional entry without altering B ranks or its exit discipline."""
from dataclasses import replace
import numpy as np
from ..shortlist import prepare
from ..stages import low_atr
from ..data import C
from ..evaluate import emit
from ..account import Costs
from ..rebuild.book import TESTS
from .orders import execute,Bid
from .outcome import play
from .ledger import feed,original,simulate,compare
from .supplement import pressure
from .statistics import period

WINDOWS=('hist','follow','all','test','old','prior')


def flatix(rows):
    return np.array([i for row in rows for i in row],int)


def outcome(db,ix,bid,custom=None):
    pivot=None
    if custom:
        pivot=(1+custom)*db.tape[db.lut[db.t[ix],db.sid[ix]],C]
    return play(db,execute(db,ix,bid,pivot))


def stop(db,ix,bid=Bid('plus1'),terms=TESTS['strict'],custom=None,**kw):
    return feed(db,outcome(db,ix,bid,custom),classic=terms,**kw)


def stability(db,rows,group):
    ix=flatix(rows)
    strict=TESTS['strict']
    base=original(db,rows)
    main=Bid('plus1')
    order=stop(db,ix,main)
    table={'B':[base],'B8':[replace(base,cap=.08)],'B7':[replace(base,cap=.07)],
           'plus1':[order],'one8':[replace(order,cap=.08)]}
    for code,bid in (
            ('touch',replace(main,proof='touch')),('fullCap',replace(main,proof='fullCap')),
            ('market',replace(main,gap='market')),('rest',replace(main,gap='rest')),
            ('noAuction',replace(main,gap='skip')),('tight',replace(main,chase=.005)),
            ('wide',replace(main,chase=.025)),('large',replace(main,cross=.003)),
            ('tiny',replace(main,cross=.0005)),('up05',Bid('plus05')),('up2',Bid('plus2'))):
        table[code]=[stop(db,ix,bid)]
    for pt in (25,75,125,150,175,250):
        table['bp'+str(pt)]=[stop(db,ix,Bid('custom'),custom=pt/10000.)]
    compare(db,table,WINDOWS,'threshold',group=group,control='B',
            pairs=[('plus1','B8'),('touch','B8'),('one8','B8')],
            curve=('plus1','B','B8','touch','fullCap','rest','up2'))
    for k in ('B','B8'):
        pressure(db,dict(study='threshold',group=group),table[k],table['plus1'],k)
    for k in ('plus1','touch','up2'):
        check_budget(db,table[k][0],base,group,k)
    events={}
    for value in (5,10,20,30,50):
        slip=value/10000
        terms=replace(strict,costs=Costs(slip=slip,through=.001))
        events[str(value)+'B']=[original(db,rows,classic=terms)]
        events[str(value)+'bid']=[stop(db,ix,replace(main,slip=slip),terms)]
        events[str(value)+'touch']=[stop(db,ix,replace(main,slip=slip,proof='touch'),terms)]
    compare(db,events,('all','hist','test','follow'),'friction',group=group,
            control=None,pairs=[(str(k)+a,str(k)+'B') for k in (5,10,20,30,50) for a in ('bid','touch')])
    subset={k:table[k] for k in ('B','B8','plus1','touch','rest','up2')}
    compare(db,subset,('all','test'),'small',group=group,control='B',capital=1e7)


def check_budget(db,x,base,group,k):
    """Retrospective exposure matching. Never a sizing estimate for future orders."""
    for p in ('all','hist','test','follow'):
        span=period(db,p)
        b=simulate(db,[base],span)
        r=simulate(db,[x],span)
        scale=r.exposure.mean()/b.exposure.mean()
        # Synthetic account holds a constant cash proportion at zero interest.
        daily=b.series()*scale
        ratio=np.cumprod(np.r_[1,1+daily])
        d=simulate(db,[replace(base,cap=min(.1,.1*scale))],span)
        z=100*(ratio[-1]**(1/b.length)-1)
        def sharpe(returns):return returns.mean()/returns.std()*np.sqrt(252)
        emit('rsExposure',period=p,group=group,mode=k,scale=scale,bCagr=b.metrics()['cagr'],
             cagr=r.metrics()['cagr'],aExposure=b.exposure.mean()*100,exposure=r.exposure.mean()*100,
             dd=r.metrics()['dd'],sharpe=sharpe(r.series()),controlSharpe=sharpe(daily),cashCagr=z,
             cashDD=100*(ratio/np.maximum.accumulate(ratio)-1).min(),sizedCagr=d.metrics()['cagr'],
             sizedDD=d.metrics()['dd'],sizedExposure=d.exposure.mean()*100)


def study(db):
    top=prepare(db)
    for group,rows in [('ten',top),('eight',low_atr(db,top))]:
        stability(db,rows,group)
