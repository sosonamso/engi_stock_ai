"""Whole-share, multi-session exit stress. No changes to the reference engine."""
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import math
import numpy as np

from ...account import Trade,Result
from ...data import SEG,VOL,O,H,L,C,FEE,HOLD
from ..ledger import Order
from .deployment import capacity


@dataclass(frozen=True)
class Sale:
    rate:float=0.
    realized:bool=False
    rest:bool=False
    stops:bool=False
    discount:float=0.

    def __post_init__(self):
        if not 0<=self.rate<=.05 or not 0<=self.discount<=1:raise ValueError('terms')
        if not self.rate and (self.rest or self.realized or self.stops or self.discount):raise ValueError('cap')


RULES=dict(free=Sale(),daily=Sale(capacity(0)),flat=Sale(capacity(5)),
    thin=Sale(capacity(5)/5),actual=Sale(capacity(5),realized=True),
    rest=Sale(capacity(5),rest=True),stops=Sale(capacity(5),stops=True),
    haircut=Sale(capacity(5),discount=.30))


class Supply:
    def __init__(self,db):
        self.db=db
        self.trailing=lru_cache(maxsize=150000)(self._average)

    def _average(self,t,k,segment):
        if t<20:raise ValueError('short history')
        h=self.db.tape[self.db.lut[t-20:t,k]]
        if not ((h[:,SEG]==segment).all()and (h[:,VOL]>0).all()):raise ValueError('volume basis')
        return h[:,VOL].mean()

    def shares(self,t,lot,rule,signal,bar):
        if not rule.rate or (rule.stops and signal!='stop'):return lot.qty
        # The observed volume is in adjusted units. Use the original share
        # scale, so a subsequent split cannot create or remove notional.
        v=self.trailing(t,lot.k,lot.seg)*rule.rate
        if rule.realized:v=min(v,.05*bar[VOL])
        return math.floor(v*lot.basis/lot.raw)


@dataclass
class Detail:
    reason:str=''
    due:int=-1
    first:int=0
    days:int=0
    duration:int=0
    excess:int=0
    terminal:int=0
    residual:float=0.
    broken:int=0
    hypothetical:float=0.
    risk:float=0.
    missing:float=0.


class Staged:
    """The first decision always comes from the unaltered account position."""
    def __init__(self,lot,rule,supply):
        self.lot=lot
        self.rule=rule
        self.supply=supply
        self.left=lot.qty
        self.cash=0.
        self.started=False
        self.finished=False
        self.rest=False
        self.lost=False
        self.rec=Detail()

    @property
    def value(self):
        return self.left*self.lot.raw*self.lot.mark

    def unit(self,t,quote,broken=False):
        x=self.lot
        fee=FEE+x.db.tax[t]
        return x.raw*quote*((1.-fee-x.costs.slip)if broken else (1.-fee)*(1.-x.costs.slip))

    def update(self,t,last):
        x=self.lot
        if self.finished or t<x.t:raise ValueError('time')
        age=t-x.t+1
        initial=not self.started
        table=x.db.tape[x.db.lut[t,x.k]]
        mark=x.mark
        reason=''
        quote=0.
        pinned=False
        broken=False
        if initial:
            sold=x.update(t,last)
            # No split sales before this first unconditional exit decision.
            if sold is None:
                assert x.left==x.qty and not x.proceeds
                return 0.,None
            reason=sold.reason
            quote=sold.proceeds/sold.qty
            self.started=True
            self.rec=Detail(reason=reason,due=t,hypothetical=sold.proceeds)
            broken=reason=='break'
            pinned=bool(not broken and table[H]==table[L]and table[H]/x.basis<.72*mark)
        else:
            self.lost|=table[SEG]!=x.seg
            if self.lost:
                if not last and age<HOLD:return 0.,None
                quote=self.unit(t,x.mark*(1-x.costs.cut),True)
                broken=True
            else:
                op,cl,hi,lo=table[O:L+1]/x.basis
                pinned=bool(hi==lo and hi<.72*mark)
                x.mark=cl
                if self.rest and not pinned:
                    hit=max(op,hi/(1+x.costs.through))>=1.15-1.e-10
                    if hit:
                        reason='target'
                        quote=self.unit(t,max(1.15,op))
                    elif age>=HOLD or last:
                        reason='time'
                        quote=self.unit(t,cl)
                    else:
                        self.rest=not (cl<=x.stop+1.e-10)
                        return 0.,None
                else:quote=self.unit(t,op)
        record=self.rec
        if broken:
            n=self.left
            record.broken=1
        elif pinned and self.rule.rate:
            n=0
        else:
            n=min(self.left,self.supply.shares(t,x,self.rule,record.reason,table))
            # Ex-post diagnostic only. It never modifies the free rule.
            observed=table[VOL]*x.basis/x.raw
            if n>.05*observed:record.excess+=1
        assert 0<=n<=self.left and quote>=0.
        if initial:
            record.first=n
            record.risk=x.cost*(1-n/x.qty)
            record.missing=(x.qty-n)*quote
        cash=sold.proceeds if initial and n==x.qty else n*quote
        if n and not broken:record.days+=1
        self.left-=n
        if self.left and last:
            # Unplaced shares are explicitly marked at the cutoff; this is
            # not a fill, cannot fund any purchase and is counted separately.
            record.terminal=self.left
            record.residual=self.left*self.unit(t,x.mark)
            cash+=record.residual*(1.-self.rule.discount)
            self.left=0
        self.cash+=cash
        if not self.left:
            record.duration=t-record.due
            self.finished=True
            sold=Trade(x.ix,x.t,t,x.qty,x.cost,self.cash,x.peak,'break' if record.broken else record.reason)
            return cash,sold
        if not pinned:
            self.rest=bool(self.rule.rest and reason=='target' and age<HOLD and x.mark>x.stop+1.e-10)
        return cash,None


def tape(db,src,span,capital,m,rule,supply,*,position=Staged):
    """Single-session orders. Credit each sale after all today's buying."""
    if not (src.tag=='B' and src.size==0 and src.daily==src.seats==10 and src.auction is None
            and src.y is not None and src.flat<0 and src.y.start.wait==1):
        raise ValueError('unsupported order type')
    if capital<=0 or m not in (0,5):raise ValueError('size')
    rate=capacity(m)
    a,b=span
    if not 0<=a<b<db.days:raise ValueError('span')
    cash=float(capital)
    nav=[cash]
    held={}
    offered=peak=0
    trades=[]
    records=[]
    exposure=[]
    for t in range(a,b+1):
        s=t-1
        room=10-len(held)
        todo={}
        free=cash
        if t>a and room:
            allotment=free/room
            for j in src.queue[s]:
                i=src.ids[j]
                if db.t[i]!=s:raise ValueError('signal')
                k=db.sid[i]
                if k in held or k in todo:continue
                pct=src.cap if np.ndim(src.cap)==0 else src.cap[j]
                bound=src.y.start.reserve[j]
                size=min(pct*nav[-1],allotment,free,math.expm1(db.x[i,44])*rate)
                if bound<=0:raise ValueError('price')
                n=math.floor(size/bound)
                if n<=0:continue
                if src.y.start.closed[j]!=t:raise ValueError('expiry')
                free-=n*bound
                todo[k]=Order(src,j,i,n,n*bound,t)
                offered+=1
                if len(todo)>=room:break
        peak=max(peak,len(held)+len(todo))
        assert free>=-.01 and peak<=10
        for k,order in todo.items():
            q=order.activate(db,t)
            if q is None:continue
            assert 0<q.cost<=order.reserve+.01 and k not in held
            held[k]=position(q,rule,supply)
            cash-=q.cost
        assert cash>=-.01
        exposure.append(1-cash/nav[-1])
        value=0.
        for k,v in list(held.items()):
            earned,sold=v.update(t,t==b)
            cash+=earned
            if sold is not None:
                trades.append(sold)
                records.append(v.rec)
                del held[k]
            else:value+=v.value
        nav.append(cash+value)
    assert not held and len(trades)==len(records)
    assert abs(nav[-1]-capital-sum(u.proceeds-u.cost for u in trades))<.10
    years=(date.fromisoformat(db.dates[b])-date.fromisoformat(db.dates[a])).days/365.25
    q=Result(np.asarray(nav),np.asarray(exposure),trades,a,b,years,offered)
    q.records=records
    q.peak_slots=peak
    return q


def fixed(db,src,base,rule,supply):
    """No feedback. New exit proceeds on identical buys, not an admissible NAV."""
    index={v:j for j,v in enumerate(src.ids)}
    if len(index)!=len(src.ids):raise ValueError('duplicate order')
    out=[]
    for z in base.trades:
        j=index[z.ix]
        lot=Order(src,j,z.ix,z.qty,z.cost,z.day).activate(db,z.day)
        assert lot is not None and abs(lot.cost-z.cost)<.001
        pos=Staged(lot,rule,supply)
        # No action can depend on these reference comparisons.
        sold=None
        for t in range(z.day,base.last+1):
            _,sold=pos.update(t,t==base.last)
            if sold is not None:break
        assert pos.rec.due==z.end and abs(pos.rec.hypothetical-z.proceeds)<.001
        assert sold is not None and sold.end>=z.end
        out.append(sold.proceeds-z.proceeds)
    return np.asarray(out)


def equivalent(ref,v):
    np.testing.assert_allclose(ref.nav,v.nav,atol=.02,rtol=1.e-10)
    np.testing.assert_allclose(ref.exposure,v.exposure,atol=1.e-8,rtol=0)
    if ref.offered!=v.offered or len(ref.trades)!=len(v.trades):raise ValueError('counts')
    for x,y in zip(ref.trades,v.trades,strict=True):
        assert (x.ix,x.qty,x.day,x.end,x.reason)==(y.ix,y.qty,y.day,y.end,y.reason)
        assert abs(x.cost-y.cost)<.01 and abs(x.proceeds-y.proceeds)<.01
