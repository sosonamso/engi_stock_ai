"""Price-only execution checks. One record per prior close and issue."""
from collections import Counter
from dataclasses import dataclass,replace
from pathlib import Path
import hashlib,json
import numpy as np
from ..orders import Bid,lines
from .. import minute_audit as m
from ...evaluate import emit
from ...data import FEE
from . import micro as t
from .clocksample import SAMPLE


@dataclass
class Case:
    issuer:int
    base:int
    board:int
    d:object
    next:int=0
    flags:tuple=()
    budget:float=1.e7
    ix:int=-1
    scale:int=1

    def signal(self,bid):
        return t.event(self.d,*map(int,lines(self.base,0.,0.,self.board,True,bid)),slip=bid.slip)


def metric(c,e,mode,window=None,cash=None):
    d=c.d
    limit=e.cap
    budget=c.budget if cash is None else cash
    if mode=='B':limit=c.base*1.05*1.001
    size=t.order_size(limit,budget)
    start=e.trigger
    hit=start>=0
    if window is not None:
        state,p=t.tape(d,e,window)
        r=t.settle(p,size)
        if not r.qty and state=='fill':state='small'
        qty,price,at=r.qty,r.price,r.first
    else:
        if mode=='B':
            price=float(d.o[0])*1.001 if d.o[0]<=c.base*1.05 else 0.
        else:price=float(getattr(e,mode))
        qty=size if price else 0
        state='fill' if qty else 'unfilled'
        at=d.at[start] if hit and qty else -1
    yes=qty>0
    share=qty/max(1,size)
    unit=t.net(price,d.close) if yes else 0.
    checked=bool(e.proof)
    old=t.net(e.proof,d.close)
    val=t.net(e.touch,d.close)
    delayed=at-d.at[start] if start>=0 and at>=0 else 0
    cap=qty*price*(1.+FEE)
    assert 0<=cap<=budget+.01
    return dict(issuer=c.issuer,day=d.key,hit=int(hit),activate=int(bool(e.touch)),
        paid=price if yes else 0,slip=(price/e.daily-1)*1e4 if yes else 0,
        over=(price/e.goal-1)*1e4 if yes else 0,delay=delayed*c.scale,
        first=bool(e.first),proof=checked,opening=e.opening,
        yes=yes,full=yes and qty==size,portion=share,cash=cap,wanted=budget,at=state,
        before=bool(yes and price<e.goal),jump=bool(yes and price>e.goal),
        net=unit,old=old,contact=val,ev=share*unit,uses=unit*cap/budget,
        next=share*t.net(price,c.next) if yes and c.next else 0.,known=bool(c.next),
        ret=100*(d.close/e.goal-1) if hit else 0.,chg=100*(d.close/d.o[0]-1.))


def summary(items):
    n=len(items)
    acc=Counter(a['at'] for a in items)
    def val(key,where=None):
        return np.array([x[key] for x in items if where is None or where(x)],float)
    positive=val('yes').astype(bool)
    touched=val('activate').astype(bool)
    hit=val('hit').astype(bool)
    checked=val('proof').astype(bool)
    known=val('known').astype(bool)
    parts=val('portion')
    yes=positive.sum()
    paid=val('cash')
    pct=val('net')
    info=dict(n=n,dates=len(set(x['day'] for x in items)),issues=len(set(x['issuer'] for x in items)),
        fills=yes,full=val('full').sum(),partial=yes-val('full').sum(),activation=touched.sum(),
        triggers=hit.sum(),opened=val('opening').sum(),daily=checked.sum(),minute=val('first').sum(),
        both=(positive&checked).sum(),lost=(~positive&checked).sum(),extra=(positive&~checked).sum(),
        missing=(touched&~positive).sum(),states=dict(acc))
    if n<10 or yes<10:return info
    return0=val('ev')
    prior=val('old')
    amount=val('wanted')
    def stat(x):return x.mean() if len(x)>=10 else None
    mask=hit&positive
    spread=val('slip')[positive]
    pooled=val('contact')
    w=100*parts[hit].mean() if hit.sum()>=10 else None
    info.update(meanPart=100.*parts[positive].mean(),triggerYield=w,
        committed=100*paid.sum()/amount.sum(),avg=pct[positive].mean(),fullEV=stat(pct[val('full')>0]),
        win=100*(pct[positive]>0).mean(),negative=stat(100.*(pct[positive]<0)),
        ev=return0.mean(),account=val('uses').mean(),pnl=(pct*paid/100.).sum(),
        weighted=(paid*pct).sum()/paid.sum(),oldEV=prior.mean(),adv=return0.mean()-prior.mean(),
        known=known.sum(),nextEV=stat(val('next')[known]),late=val('before').sum(),
        same=stat(prior[positive&checked]),skipped=stat(prior[~positive&checked]),
        delay=stat(val('delay')[mask]),bp=spread.mean(),bpBand=np.percentile(spread,[10,50,90]),
        gap=val('over')[positive].mean(),expensive=(spread>=25.-1.e-8).sum(),
        drag=stat(val('slip')[positive&checked]),costLost=stat(pooled[~positive&touched]),
        thin=stat(pct[positive&~checked]),gapEV=stat(pct[positive&val('opening').astype(bool)]))
    return info


def table(cases,*,extra=True):
    bid=Bid('plus1')
    events=[c.signal(bid) for c in cases]
    out={}
    def add(key,w=None,cash=None,x=events):
        out[key]=[metric(c,e,key,w,cash) for c,e in zip(cases,x)]
    for k in ['B','touch','proof','first']:add(k)
    for k,w in t.settings().items():add(k,w)
    if extra:
        for v in (100,500,3000):
            add('won'+str(v),t.BASE,v*10000)
        for v in (0,25,50,100,250):
            y=[c.signal(replace(bid,chase=v/1.e4)) for c in cases]
            add('band'+str(v),t.BASE,x=y)
        for v in ('plus05','plus2','plus4'):
            y=[c.signal(replace(bid,kind=v)) for c in cases]
            add(v,t.BASE,x=y)
    return out


def pilot(path):
    clock=[]
    h=hashlib.sha256()
    for i in range(80):
        data=(path/f'{i:03d}.json').read_bytes()
        h.update(hashlib.sha256(data).digest())
        d=m.parse(data)
        for j in range(1,len(d)):
            a,b=d[j-1:j+1]
            if not a.closed or not b.closed or not b.initial:continue
            nxt=int(d[j+1].close) if j+1<len(d) and d[j+1].closed else 0
            flags=('any','full') if a.full and b.full else ('any',)
            clock.append(Case(i,int(a.close),i%2,b,nxt,flags))
    assert h.hexdigest()==SAMPLE
    return clock


def report(cases,groups,extra=True):
    values=table(cases,extra=extra)
    for key in groups:
        ok=np.array([key in c.flags for c in cases],bool)
        for name,items in values.items():
            payload=summary([r for r,y in zip(items,ok) if y])
            emit('rsMinutes',group=key,mode=name,**payload)
            if key not in ('any','full','sample','pass','rank'):continue
            if name not in ('B','proof','touch','first','main','guard','cross','confirm','noLimit'):continue
            for day in sorted(set(c.d.key for c,y in zip(cases,ok) if y)):
                rows=[r for r,y in zip(items,ok) if y and r['day']==day]
                if len(rows)<10:continue
                q=summary(rows)
                emit('rsDay',group=key,mode=name,day=day,
                     **{k:q.get(k) for k in ('n','fills','full','partial','triggers','daily',
                            'ev','avg','win','bp','adv','triggerYield','weighted')})


if __name__=='__main__':
    import sys
    report(pilot(Path(sys.argv[1])),('any','full'))
