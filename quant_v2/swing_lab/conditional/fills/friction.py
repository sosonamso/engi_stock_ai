"""Provenance of the apparent breakout advantage with a fixed prior queue."""
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ...shortlist import prepare
from ..opportunity import labels,paired,reconcile
from ..statistics import period
from ..ledger import compare
from .execution import (recovery_arms,plan,source,rise,bid_limit,candles,bundle)

PERIODS=('all','hist','old','prior','test','follow',('20260101','20261214'))


def partition(a,candidate):
    x=a.base
    z=candles(a.db,x)
    labels=np.full(len(x.ix),'other',dtype='U18')
    def group(where,value):labels[(labels=='other')&where]=value
    fill=candidate.y.start.fill
    group(~z.good,'invalid')
    group(z.op>x.cap,'gap')
    group((z.hi==z.lo)&(z.hi>=x.price),'locked')
    group(z.hi<x.price-1.e-7,'never')
    group(x.fill&fill&x.atgap,'opening')
    group(x.fill&fill&~x.atgap,'later')
    group(fill&(x.cancel=='slipCap'),'capSlip')
    group(fill,'reversal')
    return labels


def breakdown(a,table):
    y=labels(a.db,table['B'],a.ix)
    g=partition(a,table['live'])
    cases={'B':y}
    for tag in ('one','live','full','rest1'):
        z=labels(a.db,table[tag],a.ix)
        cases[tag]=z
        verified=reconcile(a.db,table[tag],z)
        emit('rsMatched',mode=tag,n=verified)
        for p in PERIODS:
            span=period(a.db,p)
            emit('rsIntent',mode=tag,period=p,**paired(a.db,y,z,span,y.mature))
    for p in PERIODS:
        start,end=period(a.db,p)
        mask=(y.t>=start)&(y.t+HOLD<=end)
        n=mask.sum()
        assert n
        total=0
        for tag in sorted(set(g)):
            ok=mask&(g==tag)
            count=ok.sum()
            total+=count
            rec=dict(period=p,slice=tag,n=count,offers=n,days=len(set(y.t[ok])))
            for name,z in cases.items():
                yes=ok&z.fill
                if yes.sum()<10:
                    rec[name]=dict(n=yes.sum())
                    continue
                gain=100*z.gain[yes]
                rec[name]=dict(n=yes.sum(),ev=gain.mean(),win=100*(gain>0).mean(),
                    target=z.hit[yes].sum(),stop=z.stop[yes].sum(),contribution=gain.sum()/n,
                    weighted=100*z.gain[ok].mean())
            if count>=10:
                rec['delta']=100*(cases['live'].gain[ok]-y.gain[ok]).sum()/n
                rec['oldDelta']=100*(cases['one'].gain[ok]-y.gain[ok]).sum()/n
            emit('rsSplit',**rec)
        assert n==total


def trial(a):
    x=a.base
    live=rise(a)
    return {
        'B':a.opening,
        'one':source(a,x,'mark','none'),
        'rebased':source(a,x,'paid','none'),
        'post':source(a,x),
        'observe':source(a,live,'mark','none'),
        'live':source(a,live),
        'full':source(a,rise(a,style='full')),
        'gapRest':source(a,rise(a,style='fade')),
        'later':source(a,rise(a,where='later')),
        'opening':source(a,rise(a,where='opening')),
        'rest0':source(a,bid_limit(a,0.),postpone='later'),
        'rest1':source(a,bid_limit(a),postpone='later'),
        'restATR':source(a,bid_limit(a,0.,atr=.5),postpone='later'),
    }


def study(db):
    top=prepare(db)
    for tag,arm in recovery_arms(db).items():
        a=plan(db,top,tag)
        entries=trial(a)
        slim=replace(arm,daily=2)
        book=bundle(entries,slim)
        book.update({k+'Solo':[entries[k]] for k in ('B','one','live','rest1')})
        book.update({k+'R':[entries[k],arm] for k in ('B','one','live')})
        if tag=='regular':breakdown(a,entries)
        pairs=[('live','one'),('live','post'),('post','rebased'),('rebased','one'),
               ('live','liveSolo'),('liveSolo','BSolo'),('liveR','BR'),('live','BSolo'),('B','BSolo')]
        compare(db,book,PERIODS,'activation',group=tag,control='B',pairs=pairs,
                curve=('B','BSolo','one','live','liveSolo','rest1'))
