"""Upper bounds on a second closing tranche of previously known sells."""
from dataclasses import dataclass
from functools import partial
import math
import numpy as np

from ...account import Trade
from ...data import O,C,L,H,VOL,FEE,SEG
from ...shortlist import prepare
from ...evaluate import emit
from ..statistics import period
from .execution import plan
from .hold_trials import tables
from .rulecheck import book,SIZES
from .learn_compare import ERAS
from .nu_sells import Staged,Supply,RULES,tape,equivalent
from .nusale import indicators
from .nuroute import paths
from .nu_error import Family,adjusted


@dataclass(frozen=True)
class Profile:
    policy:str='flat'
    window:int=0
    price:int=C

    def __post_init__(self):
        if self.policy not in ('flat','free','haircut')or self.window not in (0,15,38):raise ValueError('rule')
        if self.price not in (O,C,L)or (self.window and self.policy=='free'):raise ValueError('clock')


NAMES=('B','lower','NU','higher')
CLOCK=dict(free=Profile('free'),flat=Profile(),small=Profile(window=15),
           finish=Profile(window=38),early=Profile(window=38,price=O),low=Profile(window=38,price=L),
           haircut=Profile(policy='haircut',window=38))
ORDER=tuple((k,mode)for k in NAMES for mode in CLOCK)


class Extension(Staged):
    """Single extra sale. The trigger itself may never unlock a later print
    unless the instruction was established at the preceding close."""
    def __init__(self,lot,rule,supply,*,profile):
        super().__init__(lot,rule,supply)
        self.profile=profile
        self.first_zero=0
        self.zero_days=0
        self.total_days=0
        self.second=0
        self.second_cash=0.
        self.thin=False
        self.candidates=0
        self.value_seen=0.

    def update(self,t,last):
        x=self.lot
        bar=x.db.tape[x.db.lut[t,x.k]]
        before=self.left
        active=self.started
        previous=x.mark
        first,sold=super().update(t,last)
        r=self.rec
        regular=self.started and not self.lost and not r.broken
        pinned=regular and bar[H]==bar[L]and bar[H]/x.basis<.72*previous
        if regular and not pinned:
            self.total_days+=1
            if self.supply.shares(t,x,self.rule,r.reason,bar)==0:
                self.zero_days+=1
                if not active:self.first_zero=1
        allowed=(active or r.reason=='stop')and self.profile.window
        extra=0.
        if sold is None and allowed and regular and not last and self.left and not pinned:
            # Even after a zero opening tranche, reserve the same slot.
            assert self.started and bar[SEG]==x.seg and self.rule.rate and not self.rest
            q0=before-self.left
            self.candidates+=1
            self.value_seen+=self.value
            # Size set before the open from the preceding 20 sessions.
            desired=math.floor(self.supply.trailing(t,x.k,x.seg)*(.05*self.profile.window/380)*x.basis/x.raw)
            # This is an ex-post volume guard, never a selection input.
            actual=math.floor(.05*bar[VOL]*x.basis/x.raw)
            n=min(self.left,max(0,min(desired,actual)-q0))
            if n:
                assert q0+n<=min(desired,actual)
                price=bar[self.profile.price]/x.basis
                extra=n*self.unit(t,price)
                self.left-=n
                self.cash+=extra
                self.second+=1
                self.second_cash+=extra
                self.thin|=not q0
                if not active:
                    r.first+=n
                    r.risk=x.cost*self.left/x.qty
                    r.missing=r.hypothetical*self.left/x.qty
                if not q0:r.days+=1
                if not self.left:
                    self.finished=True
                    r.duration=t-r.due
                    sold=Trade(x.ix,x.t,t,x.qty,x.cost,self.cash,x.peak,r.reason)
        if sold is not None:
            r.extra=dict(first_zero=self.first_zero,zero_days=self.zero_days,total_days=self.total_days,
                 added=self.second,soldExtra=int(self.second>0),proceeds=self.second_cash/1.e6,
                 thin=int(self.thin),candidates=self.candidates,remaining=self.value_seen/1.e6)
        return first+extra,sold


def extended(db,src,span,size,m,mode,supply):
    v=CLOCK[mode]
    return tape(db,src,span,size*1.e6,m,RULES[v.policy],supply,position=partial(Extension,profile=v))


def metrics(r):
    q=indicators(r)
    assert len(r.records)>=10
    q.update({k:sum(z.extra[k]for z in r.records)for k in r.records[0].extra})
    return q


def matrix():
    keys=[]
    weights=[]
    def compare(a,b):
        x=np.zeros(len(ORDER))
        x[ORDER.index(b)],x[ORDER.index(a)]=1,-1
        keys.append('/'.join([*a,*b]))
        weights.append(x)
    for m in CLOCK:
        for k in NAMES[1:]:compare(('B',m),(k,m))
    for k in NAMES:
        for m in ('small','finish','low','early','haircut'):compare((k,'flat'),(k,m))
    return tuple(keys),np.asarray(weights)


class ExtendedFamily:
    def __init__(self,x,years,meta):
        self.values=x
        self.attrs=meta
        labels,self.w=matrix()
        self.names=('paired',)+labels
        self.base=Family(x,meta,ORDER,years=years)

    def sample(self,*args):
        x=self.base.sample(*args)
        return x@self.w[:,1:].T


def compare(db,specs,supply,span,meta):
    logs=[]
    e=meta['entry']
    for k in NAMES:
        source=specs[k][e]
        for mode in CLOCK:
            q=extended(db,source,span,meta['size'],meta['minute'],mode,supply)
            if mode=='free':equivalent(book(db,source,span,meta['minute'],size=meta['size']),q)
            info=metrics(q)
            if mode in ('free','flat'):assert info['soldExtra']==0
            assert q.peak_slots<=10
            if mode=='finish':ref=q
            if mode=='haircut':
                # The last mark must not affect the portfolio before the cutoff.
                np.testing.assert_allclose(q.nav[:-1],ref.nav[:-1],atol=.001)
                assert abs(ref.nav[-1]-q.nav[-1]-.30*info['unplaced']*1.e6)<.01
            logs.append(np.diff(np.log(q.nav[1:])))
            emit('rsExtendCash',model=k,exit=mode,**meta,**info)
    return ExtendedFamily(np.column_stack(logs),q.length,meta)


def study(db):
    series=paths(db,prepare(db),(100,))[100]
    specs={k:tables(plan(db,series[k],'regular'))for k in NAMES}
    supply=Supply(db)
    for p in ('all','main'):
        span=period(db,ERAS[p])
        bank=[]
        for size in SIZES:
            for m in (0,5):
                for e in ('B','touch'):
                    bank.append(compare(db,specs,supply,span,dict(entry=e,size=size,minute=m,period=p)))
        for row in adjusted(bank):
            del row['control']
            a,x,b,y=row.pop('mode').split('/')
            emit('rsExtendCI',base=a,ref=x,model=b,exit=y,**row)
