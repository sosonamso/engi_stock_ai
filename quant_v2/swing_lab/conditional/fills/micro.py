"""Clock-based paper fills. Inputs are regular market trade bars, never quotes.

The API labels and venue are normalised before this module is called.
Minute 0 denotes the 09:00 opening minute. Minute 390 is the closing
auction. Do not use auction prices or data from before activation for fills.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import floor
import numpy as np
from ..orders import snap
from ..minute_audit import CONT
from ...data import FEE

# All available minute samples postdate the 2023 tick reform.
@lru_cache(maxsize=120000)
def ceil_buy(p,slip):
    return int(snap(float(p)*(1+slip),0,True))


@dataclass(frozen=True)
class Window:
    reaction:int=1     # minutes from start of the first touching bar
    duration:int=5     # minutes, not the number of prints
    volume:float=.05   # upper bound as a fraction of each minute
    slip:float=.001
    guard:str='stay'   # stay, cancel on first open below trigger or above cap
    priority:bool=True
    recheck:bool=False # wait for minute CLOSE >= trigger
    first_close:bool=False # require the first touching bar itself to close above

    def __post_init__(self):
        if (self.reaction<1 or self.duration<1 or self.duration>CONT or self.slip<0
                or not 0<=self.volume<=1 or self.guard not in ('stay','band','floor','ceiling')):
            raise ValueError('clock parameters')


BASE=Window()


@dataclass(frozen=True)
class Event:
    goal:int
    cap:int
    trigger:int
    state:str
    daily:int
    proof:int
    touch:int
    first:int
    close_confirm:int
    opening:bool


def proof(op,hi,goal,cap,slip):
    desired=ceil_buy(max(goal,op),slip)
    return (desired if hi>=desired and desired<=cap and (op>=goal or hi>=goal*1.001-1.e-7)
            else 0)


def event(d,goal,cap,slip=.001):
    if not len(d.at) or not d.closed:raise ValueError('incomplete session')
    if not 0<goal<=cap:raise ValueError('price')
    op=int(d.o[0])
    hi=int(d.h.max())
    full=ceil_buy(max(goal,op),slip)
    price=proof(op,hi,goal,cap,slip)
    def skip(state,whole=0,hit=0):
        return Event(goal,cap,-1,state,full,whole,hit,0,-1,False)
    if op>cap:return skip('gap')
    if hi<goal:return skip('below')
    if hi==d.l.min():return skip('locked')
    hit=min(hi,full,cap)
    z=np.flatnonzero((d.at<CONT)&(d.h>=goal))
    if not len(z):return skip('auction',price,hit)
    j=z[0]
    own=proof(d.o[j],d.h[j],goal,cap,slip)
    y=np.flatnonzero((d.at<CONT)&(d.c>=goal))
    return Event(goal,cap,int(j),'trigger',full,price,hit,own,
                 int(y[0]) if len(y) else -1,op>=goal)


@dataclass(frozen=True)
class Piece:
    at:int
    price:int
    qty:int  # Upper bound per minute. -1 means unrestricted.


@dataclass(frozen=True)
class Receipt:
    ordered:int
    qty:int=0
    spent:int=0
    first:int=-1
    last:int=-1
    @property
    def price(self):return self.spent/self.qty if self.qty else 0.
    @property
    def share(self):return self.qty/self.ordered if self.ordered else 0.


def tape(d,e,w=BASE):
    """Hypothetical supply after activation. Never use the later close or
    high to demand favorable continuation. If opening below cap, the
    adverse spread is bounded by both the limit and prints. If above,
    a resting limit can be filled only on a retreat. Neither the number
    of available shares nor the sequence inside a bar is known.
    """
    i=e.close_confirm if w.recheck else e.trigger
    if i<0:return e.state if e.trigger<0 else 'noClose',()
    if w.first_close and d.c[i]<e.goal:return 'rejected',()
    t0=int(d.at[i])+w.reaction
    return supplies(d,e,w,t0)


def supplies(d,e,w,t0):
    """Rest over [t0, t0 + duration), never reach the closing call."""
    if t0<0:raise ValueError('start')
    end=min(t0+w.duration,CONT)
    if t0>=end:return 'late',()
    low,high=np.searchsorted(d.at,[t0,end])
    if low>=high:return 'empty',()
    parts=[]
    through=False
    for j in range(low,high):
        op=int(d.o[j])
        if j==low:
            if w.guard in ('band','floor') and op<e.goal:return 'lost',()
            if w.guard in ('band','ceiling') and op>e.cap:return 'jump',()
        if d.l[j]>e.cap or (w.priority and d.l[j]==e.cap):continue
        through=True
        v=floor(float(d.v[j])*w.volume) if w.volume else -1
        if not v:continue
        price=min(ceil_buy(op,w.slip),int(d.h[j]),e.cap)
        assert d.l[j]<=price<=d.h[j] and price<=e.cap and t0<=d.at[j]<end
        parts.append(Piece(int(d.at[j]),price,v))
        if v<0:break
    return ('fill' if parts else 'volume' if through else 'runaway'),tuple(parts)


def settle(parts,qty):
    if qty<0:raise ValueError('quantity')
    paid=n=0
    first=last=-1
    for item in parts:
        if n==qty:break
        amount=min(qty-n,item.qty) if item.qty>=0 else qty-n
        if amount<1:raise ValueError('invalid fill')
        if not n:first=item.at
        last=item.at
        n+=amount
        paid+=amount*item.price
    return Receipt(qty,n,paid,first,last)


def order_size(cap,cash):
    return int(cash//(cap*(1+FEE)))


def net(buy,sell,tax=.002,slip=.001):
    return 100*(sell*(1-FEE-tax)*(1-slip)/(buy*(1+FEE))-1.) if buy else 0.


def settings():
    from dataclasses import replace
    q=dict(main=BASE,one=replace(BASE,duration=1),long=replace(BASE,duration=15),
           day=replace(BASE,duration=CONT),noLimit=replace(BASE,volume=0),
           onePct=replace(BASE,volume=.01),tenPct=replace(BASE,volume=.10),
           guard=replace(BASE,guard='band'),lost=replace(BASE,guard='floor'),
           confirm=replace(BASE,first_close=True),cross=replace(BASE,recheck=True),
           confirm3=replace(BASE,first_close=True,reaction=3),slow=replace(BASE,reaction=3),
           five=replace(BASE,reaction=5),thin=replace(BASE,slip=.002,volume=.01),
           queue=replace(BASE,priority=False))
    return q
