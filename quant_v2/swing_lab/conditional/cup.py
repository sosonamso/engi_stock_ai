"""Strict daily cup orders anchored entirely to the signal close."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..lead.signals import leadership
from ..lead.tickets import paths
from ..multiscale.cup import scan,take
from ..multiscale.bars import calendar
from ..multiscale.slowpivot import SLOW as original
from ..multiscale.cuptrades import trigger
from .orders import Bid,execute
from .outcome import play,FAST,SLOW
from .statistics import audit,ERAS
from .observations import market_inputs


def strict(db):
    tr=leadership(db)
    pool=take(scan(db,tr.valid,calendar(db.dates)))
    return pool.cut(pool.mask['strict']),tr


def checks(db,c):
    e=c.e
    out,meta=paths(db,e,trigger(db,c),original,c.mask['strict'])
    for p,years in ERAS.items():
        a,b=db.span(*years)
        active=(e.t>=a)&(e.t+25<=b)
        ok=active&out.fill
        emit('rsReplica',period=p,orders=active.sum(),n=ok.sum(),late=meta['late'][ok].sum(),
             hit=out.hit[ok].sum(),win=(out.net[ok]>0).sum(),ev=100*out.net[ok].mean())


def bids():
    table={k:Bid(k) for k in ('open','rim','high','plus05','plus1','plus2','plus3','plus4','halfATR','atr')}
    table.update(five=Bid(wait=5),dailyCap=Bid(wait=5,refresh=True))
    return table


def suite(db,c):
    return {k:execute(db,c.e.ix,r,c.e.peak) for k,r in bids().items()}


def study(db):
    market_inputs(db)
    c,tr=strict(db)
    checks(db,c)
    orders=suite(db,c)
    for name,r in [('slow',SLOW),('fast',FAST)]:
        results={k:play(db,x,r) for k,x in orders.items()}
        audit(db,results,ERAS,'cup',rule=name,lag=25)
        audit(db,results,('whole','test'),'cupBase5',control='five',rule=name,lag=25,brief=True)
    for wait in (1,5):
        original=Bid(wait=wait)
        terms={'base':(original,SLOW),'gapBack':(replace(original,gap='rest'),SLOW),
              'market':(replace(original,gap='market'),SLOW),
              'skip':(replace(original,gap='skip'),SLOW),'limit':(replace(original,gap='worst'),SLOW),
              'tight':(replace(original,chase=.005),SLOW),'wide':(replace(original,chase=.025),SLOW),
              'lowFirst':(original,replace(SLOW,path='lowFirst')),
              'close':(original,replace(SLOW,path='close')),
              'hard':(replace(original,cross=.002,slip=.002),
                      replace(SLOW,slip=.002,stop_extra=.002,through=.002,haircut=1.))}
        d={k:play(db,execute(db,c.e.ix,u,c.e.peak),v) for k,(u,v) in terms.items()}
        audit(db,d,ERAS,'costCup',rule=str(wait),control='base',lag=25)
    x=orders['five']
    y=play(db,x,SLOW)
    for p,years in ERAS.items():
        a,b=db.span(*years)
        q=(x.t>=a)&(x.t+25<=b)
        delta=x.day-x.t
        for j in range(1,6):
            m=q&x.fill&(delta==j)
            emit('rsDay',period=p,delay=j,n=m.sum(),orders=q.sum(),
                 wins=(y.net[m]>0).sum() if m.sum()>=10 else None,
                 ev=100*y.net[m].mean() if m.sum()>=10 else None)
        pcts=(x.price/x.base-1)*100
        cut=np.digitize(pcts,np.array([1.,2.,3.,4.,5.])+1.e-8)
        for j in range(6):
            m=q&(cut==j)
            did=m&orders['rim'].fill
            done=m&x.fill
            if m.sum()<10:continue
            emit('rsDistance',period=p,bucket=j,orders=m.sum(),one=did.sum(),five=done.sum(),
                 ev=100*y.net[done].mean() if done.sum()>=10 else None,
                 nextEV=100*y.net[did].mean() if did.sum()>=10 else None)
