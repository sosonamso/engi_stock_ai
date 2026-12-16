"""Compare original B and frozen-cup candidates under common cash constraints."""
from dataclasses import replace
import numpy as np
from ..shortlist import prepare
from ..stages import low_atr
from ..evaluate import emit
from ..rebuild.book import Strategy,replay,TESTS
from .cup import strict,bids
from .orders import Bid,execute
from .outcome import SLOW,FAST,play
from .ledger import original,feed,compare,simulate
from .statistics import period,ERAS


def baseline(db,rows,span,group):
    a=simulate(db,[original(db,rows)],span)
    b=replay(db,Strategy(rows),span,TESTS['strict'])
    np.testing.assert_allclose(a.nav,b.nav,rtol=0,atol=.001)
    assert [(v.ix,v.day,v.end,v.qty) for v in a.trades]==[(v.ix,v.day,v.end,v.qty) for v in b.trades]
    assert a.offered==b.offered
    emit('rsReconcile',group=group,obs=len(b.nav),error=np.max(np.abs(a.nav-b.nav)),
         offered=b.offered,**{k:v for k,v in b.metrics().items() if k in ('n','total','cagr','dd','win')})


def bbook(db,rows,group):
    ix=np.array([i for row in rows for i in row],dtype=int)
    baseline(db,rows,period(db,'all'),group)
    old=TESTS['strict']
    costs=TESTS['capped']
    cases={'B':[original(db,rows)]}
    intraday={}
    for k in ('open','high','plus05','plus1','plus2','plus3','plus4','halfATR','atr'):
        order=execute(db,ix,Bid(k))
        y=play(db,order,SLOW,risk=db.stops[ix])
        cases[k]=[feed(db,y,classic=old)]
        intraday[k]=[feed(db,y)]
    periods=('hist','follow','old','prior','test','all')
    compare(db,cases,periods,'Bclose',group=group,control='B',curve=('B','high','plus1','plus4'))
    compare(db,intraday,('hist','test','all'),'Bstop',group=group,curve=('open',))
    hard={'B':[original(db,rows,classic=costs)]}
    for k in ('high','plus1','plus2','plus4','halfATR'):
        y=play(db,execute(db,ix,Bid(k,slip=.002,cross=.002)))
        hard[k]=[feed(db,y,classic=costs)]
    compare(db,hard,('hist','test','all'),'Bhard',group=group,control='B')


def study(db):
    cups,_=strict(db)
    e=cups.e
    ix=e.ix
    sort=-db.x[ix,44]
    base={}
    for k,bid in bids().items():
        f=execute(db,ix,bid,e.peak)
        base[k]=feed(db,play(db,f),tag='cup',sort=sort)
    compare(db,{k:[v] for k,v in base.items()},ERAS,'cup',
            curve=('rim','five','open','dailyCap'),pairs=[('rim','five')])
    changes={}
    for wait,label in ((1,'rim'),(5,'five')):
        baseBid=Bid(wait=wait)
        item=base[label]
        changes[label]=[item]
        changes[label+'Risk']=[replace(item,size=.004)]
        for name,bid,exit_ in [
            ('Hard',replace(baseBid,cross=.002,slip=.002),
             replace(SLOW,through=.002,haircut=1.,slip=.002,stop_extra=.002)),
            ('Fast',baseBid,FAST),
            ('Rest',replace(baseBid,gap='rest'),SLOW),
            ('Close',baseBid,replace(SLOW,path='close'))]:
            v=play(db,execute(db,ix,bid,e.peak),exit_)
            changes[label+name]=[feed(db,v,sort=sort)]
    compare(db,changes,ERAS,'cupStress',control='rim')
    rows=prepare(db)
    for label,pool in [('ten',rows),('eight',low_atr(db,rows))]:
        bbook(db,pool,label)
        orig=original(db,pool)
        cases={'B':[orig]}
        for k in ('rim','five'):
            slot=base[k]
            cases[k+'After']=[orig,slot]
            cases[k+'Ahead']=[slot,orig]
            cases[k+'One']=[replace(slot,seats=1),orig]
            cases[k+'Risk']=[replace(slot,seats=2,size=.004),orig]
        compare(db,cases,('hist','follow','all','test','old','prior'),'mixCup',group=label,control='B',
                curve=('B','rimOne','fiveOne'))
