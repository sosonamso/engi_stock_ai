"""Cash ledger for precommitted orders. No signal is ranked by its fill.

An order made after today's close competes for cash and a slot *before*
tomorrow's opens. There is no use of sale proceeds or canceled-order money
during that session. Original-B opening and position management can be
replayed in the very same ledger for audit and mixed books.
"""
from dataclasses import dataclass
from datetime import date
from collections import Counter
import math
import numpy as np
from ..data import SEG,O,C,H,L,RAW,FEE
from ..account import Lot,BASE,Trade,Result
from ..evaluate import emit
from ..rebuild.book import TESTS
from ..rebuild.validation import monthly
from ..joint.accounts import effects
from .statistics import period
from .outcome import VOID


@dataclass
class Source:
    tag: str
    queue: list
    ids: np.ndarray
    y: object=None
    cap: object=.10
    size: float=0.
    daily: int=10
    classic: object=None
    seats: int=10
    flat: float=-1.
    auction: object=None  # prior-known route, indexed by offer
    on_fill: object=None  # optional research-only position constructor, after activation

    def __post_init__(self):
        # A vector is routed by local offer index j. A callable, if used,
        # receives the original panel row ids[j] instead.
        if not callable(self.cap) and np.shape(self.cap) not in ((),(len(self.ids),)):
            raise ValueError('cap must be a scalar or aligned with the offer IDs')

    def at_open(self,j):
        return self.y is None or (self.auction is not None and self.auction[j])


def feed(db,y,tag='signal',*,mask=None,sort=None,cap=.1,size=0.,daily=10,
         classic=None,seats=10,flat=-1.):
    x=y.start
    z=np.arange(len(x.ix)) if mask is None else np.flatnonzero(mask)
    order=np.arange(len(x.t)) if sort is None else np.asarray(sort)
    if len(order)!=len(x.t) or not np.isfinite(order[z]).all():raise ValueError('order')
    # Remove only instructions already invalid at the signal close.
    z=z[x.price[z]<=x.cap[z]]
    z=z[np.lexsort((z,order[z],x.t[z]))]
    queue=[[] for _ in range(db.days)]
    for j in z:queue[x.t[j]].append(j)
    return Source(tag,queue,x.ix,y,cap,size,daily,classic,seats,flat)


def original(db,rows,tag='B',*,classic=TESTS['strict'],cap=.10,size=0.,daily=10,seats=10):
    assert classic.ceiling>0 and classic.costs.lag==1 and not classic.close
    return Source(tag,rows,np.arange(len(db.t)),None,cap,size,daily,classic,seats)


@dataclass
class Order:
    source: Source
    j: int
    ix: int
    qty: int
    reserve: float
    until: int
    def activate(self,db,t):
        src,j,ix,qty=self.source,self.j,self.ix,self.qty
        k=db.sid[ix]
        prior,bar=db.tape[db.lut[t-1:t+1,k]]
        if src.at_open(j):
            assert t==db.t[ix]+1
            terms=src.classic
            limit=prior[C]*(1+terms.ceiling)
            if (not bar[SEG] or bar[SEG]!=prior[SEG] or not 0<bar[O]<=limit
                    or bar[RAW]>limit*prior[RAW]/prior[O] or bar[O]>=1.28*prior[C]
                    or not math.isclose(bar[RAW]/bar[O],prior[RAW]/prior[O],rel_tol=1.e-6)):
                return None
            return Lot(db,ix,t,bar,qty,BASE,terms.costs)
        x=src.y.start
        if x.day[j]!=t:return None
        if src.on_fill is not None:return src.on_fill(self,db,t,bar)
        if src.classic is None:return Position(self,t)
        # Same original close-based B barriers, measured on the trigger or
        # opening print. Charge simulated tick slippage only on the purchase.
        bar=bar.copy()
        bar[RAW]=x.raw[j] if x.rested[j] else max(x.price[j],bar[RAW])
        bar[O]=bar[RAW]/x.ratio[j]
        lot=Lot(db,ix,t,bar,qty,BASE,src.classic.costs)
        lot.cost=qty*x.raw[j]*(1.+FEE)
        lot.late=bool(x.rested[j])
        return lot


class Position:
    def __init__(self,order,t):
        self.order=order
        self.day=t
        src,j=order.source,order.j
        x=src.y.start
        self.raw=x.raw[j]
        self.basis=self.raw/x.ratio[j]
        self.cost=order.qty*self.raw*(1 if src.flat>=0 else 1+FEE)
    def update(self,db,t,last):
        o=self.order
        y,j=o.source.y,o.j
        reason=''
        if y.end[j]==t:
            reason=('','target','stop','time','break','recovery')[y.reason[j]]
            net=y.net[j]
        else:
            assert y.end[j]<0 or y.end[j]>t
            p=db.tape[db.lut[t,db.sid[o.ix]]]
            assert p[SEG]==y.start.seg[j]
            self.value=o.qty*self.raw*p[C]/self.basis
            if last:
                reason='end'
                # Forced terminal liquidation on the known final close.
                if o.source.flat>=0:net=p[C]/self.basis-1.-o.source.flat
                else:net=self.value/self.cost*(1-FEE-db.tax[t])*(1.-y.sale_slip)-1.
        if not reason:return None
        return Trade(o.ix,self.day,t,o.qty,self.cost,self.cost*(1.+net),0.,reason)


def simulate(db,sources,span,*,capital=100_000_000.,slots=10,daily=10,participation=.005,auction_sizing=False,journal=None):
    assert len({a.tag for a in sources})==len(sources) and slots>0 and capital>0
    cash=float(capital)
    a,b=span
    nav=[cash]
    opened,waiting={},{}
    trades,exposure,committed=[],[],[]
    allocation=Counter()
    offered=Counter()
    profit=Counter()
    used=Counter()
    peak=0
    busy=0
    minfree=cash
    for t in range(a,b+1):
        s=t-1
        reserved=sum(q.reserve for q in waiting.values())
        free=cash-reserved
        count=slots-len(opened)-len(waiting)
        if s>=a and count>0:
            budget=free/count
            left=min(count,daily)
            for source in sources:
                if not left:break
                room=min(left,source.daily,source.seats-used[source.tag])
                if room<=0:continue
                for j in source.queue[s]:
                    ix=source.ids[j]
                    assert s==db.t[ix]
                    k=db.sid[ix]
                    if k in opened or k in waiting:continue
                    cap=(source.cap(ix) if callable(source.cap) else
                         source.cap if np.ndim(source.cap)==0 else source.cap[j])
                    if source.at_open(j):
                        q=db.tape[db.lut[s,k]]
                        per=q[C]*(1+source.classic.ceiling)*q[RAW]/q[O]*(1+source.classic.costs.slip)*(1+FEE)
                        risk=db.stops[ix] if source.size else 1.
                    else:
                        x=source.y.start
                        per=x.reserve[j] if source.flat<0 else x.cap[j]
                        if auction_sizing:
                            # Retrospective reference only. Shares priced after
                            # the opening quote, never used by a pre-set order.
                            assert x.wait==1 and x.price[j]==0 and source.flat>=0.
                            if x.day[j]==t:per=x.raw[j]
                        risk=source.y.stop[j] if source.classic is None else db.stops[ix]
                    if source.size:cap=min(cap,source.size/risk)
                    assert 0<=cap<=1 and per>0
                    size=min(cap*nav[-1],budget,free)
                    if participation:size=min(size,math.expm1(db.x[ix,44])*participation)
                    qty=math.floor(size/per)
                    if qty<=0:continue
                    hold=per*qty
                    free-=hold
                    # Release dates are read only by the daily execution loop.
                    until=t if source.at_open(j) else source.y.start.closed[j]
                    waiting[k]=Order(source,j,ix,qty,hold,until)
                    if journal is not None:
                        # Read-only snapshot of the prior-close sizing inputs.
                        journal.append((source.tag,ix,qty,hold,size,nav[-1]))
                    left-=1
                    room-=1
                    used[source.tag]+=1
                    offered[source.tag]+=1
                    if not room:break
        peak=max(peak,len(opened)+len(waiting))
        assert peak<=slots and free>=-.01 and sum(used.values())==len(opened)+len(waiting)
        minfree=min(minfree,free)
        committed.append(1-free/nav[-1])
        for k,q in list(waiting.items()):
            assert q.until>=t
            if q.until!=t:continue
            del waiting[k]
            lot=q.activate(db,t)
            tag=q.source.tag
            if lot is None:
                used[tag]-=1
                continue
            assert 0<lot.cost<=q.reserve+.01 and k not in opened
            opened[k]=(tag,lot)
            cash-=lot.cost
            allocation[tag]+=1
        assert cash>=sum(q.reserve for q in waiting.values())-.01
        exposure.append(1.-cash/nav[-1])
        busy+=bool(opened)
        value=0.
        for k,(tag,lot) in list(opened.items()):
            if isinstance(lot,Position):
                sold=lot.update(db,t,t==b)
                if not sold:value+=lot.value
            else:
                sold=lot.update(t,t==b)
                if not sold:value+=lot.raw*lot.left*lot.mark
            if sold:
                trades.append(sold)
                profit[tag]+=sold.proceeds-sold.cost
                cash+=sold.proceeds
                used[tag]-=1
                del opened[k]
        nav.append(cash+value)
    assert not opened
    assert abs(nav[-1]-capital-sum(z.proceeds-z.cost for z in trades))<.1
    assert len(trades)==sum(allocation.values()) and np.min(nav)>0
    years=(date.fromisoformat(db.dates[b])-date.fromisoformat(db.dates[a])).days/365.25
    r=Result(np.asarray(nav),np.asarray(exposure),trades,a,b,years,sum(offered.values()))
    r.committed=np.asarray(committed)
    r.checks=dict(maxSlots=peak,minCash=minfree,commit=100*r.committed.mean(),
                  reservation=100*(r.committed-r.exposure).mean(),active=busy,
                  unresolved=len(waiting),counts=dict(allocation),submitted=dict(offered),
                  contribution={k:100*v/capital for k,v in profit.items() if allocation[k]>=10})
    return r


def metrics(db,r,curve=False):
    m=r.metrics()
    if len(r.trades)<10:return dict(n=len(r.trades),offered=r.offered)
    m.update(r.checks)
    annual=np.array([db.dates[t][:4] for t in range(r.t0,r.last+1)])
    log=np.log1p(r.series())
    m['years']={k:100*np.expm1(log[annual==k].sum()) for k in np.unique(annual)}
    m['dayCount']=len(set(tr.day for tr in r.trades))
    m['turn']=sum(tr.cost/r.nav[tr.day-r.t0] for tr in r.trades)/r.length
    m['remove5']=100*np.expm1(np.sort(log)[:-5].sum())
    m['recovery']=sum(t.reason=='recovery' for t in r.trades)
    if curve:m['months']=monthly(db,r)
    return m


def compare(db,table,periods,study,*,group='all',control='open',ci=True,curve=(),pairs=(),**sim):
    for p in periods:
        span=period(db,p)
        books={k:simulate(db,v,span,**sim) for k,v in table.items()}
        info=dict(study=study,period=p,group=group)
        names=[k for k,x in books.items() if len(x.trades)>=10]
        for k,r in books.items():
            emit('rsLedger',mode=k,**info,**metrics(db,r,k in curve))
        if not ci or len(names)<2:continue
        pairs0=[(k,j) for k,j in pairs if k in names and j in names]
        if control in names:pairs0+=[(k,control) for k in names if k!=control]
        if not pairs0:continue
        x=np.column_stack([np.log1p(books[k].series()) for k in names])
        assert np.isfinite(x).all()
        for block in (20,60):
            for row in effects(x,books[names[0]].length,names,pairs0,block,4000):
                emit('rsLedgerCI',block=block,**info,**row)
