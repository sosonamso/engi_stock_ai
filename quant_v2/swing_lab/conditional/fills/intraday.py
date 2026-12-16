"""Minute analogues from the community hypotheses, not the named traders'
actual strategies. Fixed liquid reference set only. No disclosure data."""
from collections import defaultdict
from dataclasses import replace
import numpy as np
from ...evaluate import emit
from ..orders import snap,Bid
from .micro import CONT,BASE,supplies,order_size,settle,net
from .validation import mark,dated


def cumulative(d):
    x=np.zeros(CONT)
    k=d.at<CONT
    x[d.at[k]]=d.v[k]
    return np.cumsum(x)


def choose(c,e,history,kind):
    d=c.d
    prior=history[-1]
    target=e.goal
    a=d.at
    live=a<CONT
    allow=.05
    mask=live.copy()
    if kind.startswith('orb') or kind=='gap':
        if not d.initial:return 'clock',(),-1
        target=int(snap(max(d.h[:5]),c.board,True,'above'))
        mask&=a>=5
        if kind=='gap':
            if d.o[0]<1.1*c.base-1.e-7:return 'noNewsProxy',(),-1
            allow=.30
    elif kind=='priorHigh':
        target=int(snap(max(prior.h),c.board,True,'above'))
    elif kind.startswith('four'):
        target=int(snap(c.base*1.04,c.board,True))
    elif kind!='one':raise ValueError(kind)
    cap=int(snap(min(c.base*(1+allow),target*1.015),c.board,True,'down'))
    if cap<target or d.o[0]>cap:return 'gap',(),-1
    if kind in ('fourRvol','orbRvol','gap'):
        past=np.stack([cumulative(y) for y in history]).mean(0)
        if kind=='fourRvol':
            x=past[np.minimum(a,CONT-1)]
            mask&=(x>0)&(np.cumsum(d.v)>=2*x)&(d.c>=target)
        elif past[4]<=0 or sum(d.v[:5])<2*past[4]:
            return 'rvol',(),-1
    if kind=='fourVolume':
        # Closed bar only. Previous full REGULAR trading session.
        mask&=(d.c>=target)&(np.cumsum(d.v)>max(prior.volume,100000))
    idx=np.flatnonzero(mask&(d.h>=target))
    if not len(idx):return 'below',(),-1
    at=int(a[idx[0]])
    state,parts=supplies(d,replace(e,goal=target,cap=cap),BASE,at+1)
    return state,parts,cap


def window(c,db,by,days):
    t=db.t[c.ix]+1
    history=[by.get((c.issuer,j)) for j in range(t-days,t)]
    return history if all(v is not None for v in history) else None


def breakout(db,public):
    candidates={c.ix:c.signal(Bid('plus1')) for c in public}
    by={(c.issuer,db.t[c.ix]+1):c.d for c in public}
    for length in (20,10,1):
        test=[]
        for c in public:
            hist=window(c,db,by,length)
            if hist is not None:test.append((c,hist))
        kinds=['one','priorHigh','four','fourVolume','orb']
        if length>=10:kinds+=['orbRvol','fourRvol','gap']
        for kind in kinds:
            records=[]
            for c,hist in test:
                s,parts,cap=choose(c,candidates[c.ix],hist,kind)
                for amt in (1,10):
                    q=settle(parts,order_size(cap,amt*1.e6)) if cap>0 else settle([],0)
                    records.append((c,amt,int(cap>0),q))
            for h in (1,3,5,10):
                for amt in (1,10):
                    rows=[]
                    for c,size,active,q in records:
                        if amt!=size:continue
                        quote=mark(db,c,h)
                        if quote is None:continue
                        ret=net(q.price,quote[0])
                        rows.append((c.d.key,c.issuer,active,q.qty>0,0<q.qty==q.ordered,q.share,ret,
                                    ret*q.share,quote[1]))
                    if len(rows)<10:continue
                    days,issues,a,fill,full,share,r,ev,broken=zip(*rows)
                    ix=np.array(fill,bool)
                    only=np.array(r)[ix]
                    info=dict(group=length,mode=kind,budget=amt,hold=h,n=len(rows),days=len(set(days)),
                           names=len(set(issues)),signals=sum(a),fills=sum(fill),full=sum(full),
                           broken=sum(broken),activeDays=len(set(np.array(days)[ix])))
                    if ix.sum()>=10:
                        info.update(avg=only.mean(),win=100*(only>0).mean(),
                            share=100*np.mean(np.array(share)[ix]),ev=np.mean(ev),
                            worst=only.min(),paired=dated(np.array(ev)[ix],np.array(days)[ix]))
                    emit('rsCommunity',**info)
