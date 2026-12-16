"""Allocate two attempted add-on orders, with existing R2 first, on B-off dates."""
from dataclasses import fields,replace
from types import SimpleNamespace
import numpy as np
from ..features import features
from ..breadth import market,NORMAL,HARD
from ..orders import execute,Bid
from ..outcome import play
from ..ledger import feed
from .score_path import matching
from .execution import rise
from .score_tape import events

MAIN=('base','B','R2','alone','instead','high','sameDay','peer','broad','first','reset','drop',
      'one','two','five','breakout','guard','liquid','small','repeat','lightMarket','ten')
CORE=('base','B','high','sameDay','peer','first','reset','drop','one','five','breakout','guard','liquid')
STRESS=('base','high','sameDay','peer','first','breakout','guard')
CHECKS=(('high','sameDay'),('high','peer'),('high','broad'),('high','instead'),
        ('alone','R2'),('instead','B'),('first','high'),('reset','high'),('drop','high'),
        ('guard','high'),('one','high'),('five','high'),('breakout','high'))


def pair_candidates(a,values):
    """Control names selected before observing tomorrow. One per high if possible.
    Use the same ATR / value quintiles and board, then nearest 5/20d returns.
    Break collisions without replacement in descending signal turnover order.
    """
    m=matching(a)
    idx=np.flatnonzero(~m.prior&~a.db.allowed[m.t])
    chosen=idx[np.lexsort((m.i[idx],-values[m.i[idx]],m.t[idx]))]
    seen=np.zeros(len(a.t),bool)
    missing=0
    ret=a.db.x[a.i,1:3]
    for j in chosen:
        pool=m.full[m.blocks[j]:m.blocks[j]+m.size[j]]
        available=pool[~seen[pool]]
        if not len(available):
            missing+=1
            continue
        delta=ret[available]-ret[m.i[j]]
        distance=delta[:,0]**2+.25*delta[:,1]**2
        seen[available[np.argmin(distance)]]=True
    assert not a.sets['high'][seen].any() and not a.db.allowed[a.t[seen]].any()
    return seen,missing


def flags(db,mon,f):
    a=events(db,mon)
    i,t=a.i,a.t
    on=db.allowed[t]
    h=a.sets['high']&~on
    v=market(db,f,f.rsi5)
    rsi=f.only[i]&f.rsi5[i]&~on
    q=rsi&(v.rate[t]>=.10)
    if np.any(on&q):raise ValueError('B-off only')
    values=f.value[i]
    peer,missing=pair_candidates(a,values)
    day=np.bincount(t[h],minlength=db.days)>0
    masks=dict(high=h,first=a.sets['once']&~on,reset=a.sets['reset']&~on,
          drop=a.sets['drop']&~on,liquid=h&f.only[i],repeat=a.sets['again']&~on,
          sameDay=day[t]&~h,peer=peer,broad=~on,lightMarket=rsi&(v.rate[t]>=.05))
    assert all(not np.any(s&on) for s in masks.values())
    return SimpleNamespace(db=db,i=i,t=t,v=v,spans=a.spans,mask=masks,order=values,
        orig=q,lost=missing,high=h,overlap=h&q)


def combine(a,b,selector):
    """Aligned rules; only selected rows use b. Scalars must agree apart
    from duration which ledger.simulate never uses to decide placement.
    """
    if not np.array_equal(a.start.ix,b.start.ix):raise ValueError('offer alignment')
    def merge(a,b,**fixed):
        if type(a) is not type(b):raise ValueError('type')
        values={}
        for f in fields(a):
            if f.name in fixed:continue
            u,v=getattr(a,f.name),getattr(b,f.name)
            if isinstance(u,np.ndarray):
                if u.shape!=v.shape or selector.shape!=u.shape:raise ValueError('mismatched masks')
                values[f.name]=np.where(selector,v,u)
            elif u!=v:raise ValueError('conflicting scalar terms')
        return replace(a,**values,**fixed)
    start=merge(a.start,b.start)
    return merge(a,b,start=start,duration=max(a.duration,b.duration))


def ranked(turnover,primary):
    # Lexicographic rank makes priority independent of the unit of amount.
    z=np.arange(len(turnover))
    order=np.lexsort((z,-turnover,~primary))
    rank=np.empty_like(z)
    rank[order]=z
    return rank


def queued(z,mode,tag):
    if mode not in MAIN or tag not in ('regular','hard'):raise ValueError('menu')
    db=z.db
    rule=HARD if tag=='hard' else NORMAL
    primary=z.orig if mode not in ('alone','instead','B') else np.zeros(len(z.i),bool)
    active=np.zeros(len(z.i),bool) if mode in ('base','B','R2') else z.mask.get(mode,z.high)
    local=np.flatnonzero(primary|active)
    i=z.i[local]
    alt=~primary[local]
    assert not db.allowed[db.t[i]].any()
    x=execute(db,i,Bid('open',slip=rule.slip))
    y=play(db,x,rule)
    if mode in ('one','two','five','ten','guard','breakout'):
        if mode=='breakout':
            b=Bid('plus1',slip=rule.slip,cross=rule.slip)
            other=rise(SimpleNamespace(base=execute(db,i,b),db=db,bid=b))
            new=play(db,other,rule)
        elif mode=='guard':
            new=play(db,x,replace(rule,risk=.04))
        else:
            hold=dict(one=1,two=2,five=5,ten=10)[mode]
            new=play(db,x,replace(rule,recovery='',hold=hold))
        y=combine(y,new,alt)
    weight=np.where(alt&(mode=='small'),.05,.10)
    src=feed(db,y,'extra',sort=ranked(z.order[local],~alt),daily=2,cap=weight)
    return src,set(i[alt]),set(i[~alt])
