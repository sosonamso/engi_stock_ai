"""A single book with two mutually exclusive sources of NEW positions.

The sell decision is attached to the state in which a lot was selected. A
weak tape need not close a recovery trade bought under that exact condition.
"""
from dataclasses import dataclass
import numpy as np

from ..stages import low_atr
from ..account import Rule
from .book import Strategy
from .common import top, allow, states
from .recovery import blend


@dataclass(frozen=True)
class Plan:
    weak: str='H3'
    normal: str='B'
    low: float=.45
    gate: str='standard'
    safe: str='neither'
    throttle: str='none'
    sell: str='both'
    defense: str=''
    daily: int=10


def conditions(st,low=.45,gate='standard'):
    fast,slow,diff=st['fast'],st['slow'],st['delta']
    recovery=(slow<low)&(diff>0)
    bull=fast>=.5
    if gate=='better':bull &= fast>slow
    elif gate=='strong':bull &= slow>=.5
    elif gate=='broad':bull &= fast>=.6
    elif gate=='fresh':bull &= st['low']<.35
    elif gate=='gap':bull &= np.abs(fast-slow)>.1
    elif gate=='none':bull &= False
    elif gate!='standard':raise ValueError('gate')
    return recovery,bull&~recovery


def switch(db,lists,plan,*,st=None):
    st=st if st is not None else states(db)
    cold,hot=conditions(st,plan.low,plan.gate)
    p,q=st['fast'],st['slow']
    def side(name,label):
        if name=='none':return [()]*db.days
        a=lists[name]
        return low_atr(db,a) if plan.safe in (label,'both') else a
    a=side(plan.weak,'weak')
    b=side(plan.normal,'normal')
    rows=allow(blend(cold,a,b),cold|hot)
    started=cold[db.t]
    def exit_decision(lot,t,price,age):
        origin=db.t[lot.ix]
        if started[lot.ix]:
            if plan.defense=='lost' and age>=2 and p[t]<min(.35,p[origin]-.05):
                return 'reduce'
            if plan.defense=='newLow' and age>=2 and p[t]<st['low'][origin]:
                return 'reduce'
            if plan.defense=='stall' and age>=5 and price<1. and p[t]<p[origin]:
                return 'reduce'
            if plan.defense=='fade' and age>=5 and p[t]<.5 and q[t]<.5 and p[t]<p[t-1]:
                return 'reduce'
        else:
            both=p[t]<.5 and q[t]<.5
            if plan.sell=='both' and both:return 'reduce'
            if plan.sell=='loss' and both and price<1.:return 'reduce'
            if plan.sell=='two' and both and p[t-1]<.5 and q[t-1]<.5:return 'reduce'
            if plan.sell=='fast' and p[t]<.5:return 'reduce'
        return ''
    limit=plan.throttle
    def fraction(i):
        if limit=='normal' and not started[i]:return .06
        if limit=='weak' and started[i]:return .07
        if limit=='risk':return min(.1,.008/db.stops[i])
        if limit=='weakRisk' and started[i]:return min(.1,.008/db.stops[i])
        if limit=='spike' and db.x[i,32]>.06:return .05
        return .1
    return Strategy(rows,cap=fraction,policy=exit_decision,daily=plan.daily)


def rank_lists(db,scores):
    return {key:top(db,value) for key,value in scores.items()}
