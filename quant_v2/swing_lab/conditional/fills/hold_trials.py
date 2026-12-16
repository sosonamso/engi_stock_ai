"""A held position can respond to a close only at a later opening.

The single-share traces below are anonymous, ephemeral, and never exported.
Alternative exits preserve the same purchase price and baseline risk terms.
"""
from dataclasses import dataclass,replace
import numpy as np
from ...data import C,RAW,O,H,L,SEG,FEE,HOLD
from ...account import BASE,Lot
from ...evaluate import emit
from ...rebuild.validation import circular_sum
from ...joint.accounts import effects
from ..ledger import Order,metrics,simulate
from ..statistics import period
from .replay import comparable
from .attribution import shapley


WINDOWS={'main':'main','before':('20220101','20231231'),'recent':'test','y26':('20260101','20261214')}


@dataclass(frozen=True,slots=True)
class Day:
    t:int
    age:int
    price:float         # quoted close divided by the price used for exit levels
    move:float          # close to prior close
    paid:float          # quoted close divided by paid price before commission
    pct:float           # stop distance from close, positive when above
    rank:int
    points:int
    prior:int
    diff:object
    cause:str
    negative:bool
    weak:bool
    slow:bool

    @property
    def near(self):return self.pct<=.02+1.e-10
    @property
    def raw_alert(self):return self.diff is not None and self.diff<=-10
    @property
    def alert(self):return self.raw_alert and not self.near
    @property
    def loss(self):return self.paid<1.-1.e-10
    @property
    def fall(self):return self.move<0.-1.e-10
    @property
    def missing(self):return self.points<0


def decide(e):
    """All conditions see one decision close and earlier inputs only."""
    drop=e.alert
    return dict(drop=drop,ignoreNear=e.raw_alert,
        losing=drop and e.loss,winning=drop and not e.loss,
        falling=drop and e.fall,
        soft=drop and e.loss and e.fall,filter=drop and e.weak,
        peer=not e.near and e.negative and not drop,
        near=e.near,negative=e.negative,gap=e.missing,
        outside=e.rank<0,sparse=e.rank>=0 and e.missing,
        rank=e.rank>10,third=e.age==3 and e.price<1.-1.e-10,
        thirdScore=e.age==3 and e.price<1.-1.e-10 and (drop or e.negative),
        thirdPlus=drop or (e.age==3 and e.price<1.-1.e-10),
        market=e.weak and e.slow,marketLoss=e.loss and e.weak and e.slow,
        adverse=e.age>=3 and e.loss and e.fall,
        negativeLoss=e.negative and e.loss,
        off=e.weak,firstLoss=e.age==1 and e.loss)


def observe(db,mon,lot,t):
    k=lot.k
    i,prior,pts,old,change=mon.pair(db,t,k)
    bar=db.tape[db.lut[t,k]]
    prev=db.tape[db.lut[t-1,k]]
    assert bar[SEG]==prev[SEG]==lot.seg and lot.pending=='' and not lot.broken
    price=bar[C]/lot.basis
    assert price>lot.stop
    return Day(t,t-lot.t+1,price,bar[C]/prev[C]-1,price*lot.raw*(1+FEE)*lot.qty/lot.cost,
          price/lot.stop-1,int(mon.rank[i]) if i>=0 else -1,
          pts,old,change,mon.cause(db,t,i,prior),bool(i>=0 and mon.negative[i]),
          not db.allowed[t],db.breadth[t,1]<.50)


class Watch(Lot):
    def exit_condition(self,t,price,age):
        original=super().exit_condition(t,price,age)
        if original:return original
        if self.route is not None and self.route[t-self.t]:return 'review'
        return ''


@dataclass(frozen=True)
class Open:
    at_open:bool
    schedule:object=None
    def __call__(self,order,db,t,bar):
        s,j=order.source,order.j
        x=s.y.start
        b=bar.copy()
        if not self.at_open:b[RAW],b[O]=x.raw[j],x.raw[j]/x.ratio[j]
        lot=Watch(db,order.ix,t,b,order.qty,BASE,s.classic.costs)
        lot.cost=order.qty*x.raw[j]*(1+FEE)
        lot.late=not self.at_open
        lot.route=self.schedule[j] if self.schedule is not None else None
        return lot


def tables(a):
    q=comparable(a,np.ones(len(a.ix),bool))
    return {k:replace(q[k],on_fill=Open(k=='B')) for k in ('B','touch')}


def scheduled(s,signal):
    assert signal.shape==(len(s.ids),HOLD) and signal.dtype==bool
    assert not signal[:,-1].any()
    return replace(s,on_fill=replace(s.on_fill,schedule=signal))


def open_lot(db,s,j):
    x=s.y.start
    i=s.ids[j]
    return Order(s,j,i,1,x.reserve[j],db.t[i]+1).activate(db,db.t[i]+1)


@dataclass
class Trace:
    j:int
    i:int
    k:int
    origin:int
    days:list
    baseline:object


def trace(db,s,j,mon):
    lot=open_lot(db,s,j)
    if lot is None:return
    first=lot.t
    data=[]
    basis=db.tape[db.lut[first,lot.k]]
    ratio=basis[RAW]/basis[O]
    continuous=True
    for t in range(first,db.days):
        bar=db.tape[db.lut[t,lot.k]]
        locked=bar[H]==bar[L] and bar[H]<.72*lot.mark*lot.basis
        trade=lot.update(t,t==db.days-1)
        if trade:return Trace(j,lot.ix,lot.k,first-1,data,trade)
        continuous=continuous and bar[O]>0 and abs(bar[RAW]/bar[O]/ratio-1.)<=1.e-6
        if lot.broken or lot.pending or locked or not continuous:continue
        q=observe(db,mon,lot,t)
        assert q.age<HOLD
        data.append(q)
    raise ValueError('position did not close')


class Paths:
    def __init__(self,db,s,mon,begin,fn=decide):
        self.db,self.s,self.mon=db,s,mon
        self.ix={i:j for j,i in enumerate(s.ids)}
        self.first=begin
        self.traces={}
        self.answers={}
        self.selector={}
        self.forced={}
        for j,i in enumerate(s.ids):
            if db.t[i]<begin or db.t[i]+1>=db.days:continue
            rec=trace(db,s,j,mon)
            if not rec:continue
            self.traces[i]=rec
            for e in rec.days:
                for name,flag in fn(e).items():
                    if name not in self.selector:self.selector[name]=np.zeros((len(s.ids),HOLD),bool)
                    if not flag:continue
                    self.selector[name][j,e.age-1]=True
                    self.answers.setdefault((name,i),e)

    def add(self,name,mask):
        if name in self.selector:raise ValueError('name collision')
        assert mask.shape==(len(self.s.ids),HOLD) and not mask[:,-1].any() and mask.dtype==bool
        n=0
        for i,r in self.traces.items():
            for e in r.days:
                if mask[r.j,e.age-1]:
                    self.answers.setdefault((name,i),e)
                    n+=1
        assert mask.sum()==n
        self.selector[name]=mask

    def order(self,name):
        return self.s if name=='standard' else scheduled(self.s,self.selector[name])

    def sale(self,i,evt=None,last=None):
        """Forced exit on the next possible opening, obeying all exceptions."""
        r=self.traces[i]
        if last is None:last=self.db.days-1
        if r.baseline.end<last or last==self.db.days-1:
            if evt is None:return r.baseline
            last=self.db.days-1
        index=(i,evt.t if evt is not None else -1,last)
        if index not in self.forced:
            lot=open_lot(self.db,self.s,r.j)
            assert lot is not None and lot.t<=last
            if evt is not None:
                route=np.zeros(HOLD,bool)
                route[evt.age-1]=True
                lot.route=route
            for t in range(lot.t,last+1):
                trade=lot.update(t,t==last)
                if trade:break
            assert trade and (evt is None or evt.t>=last or trade.end>evt.t)
            self.forced[index]=trade
        return self.forced[index]

    def maturity(self,span,ids=None):
        a,b=span
        return [r for r in self.traces.values() if a<=r.origin and r.origin+HOLD<=b
                and (ids is None or r.i in ids)]

    def effect(self,i,evt,last):
        x=self.sale(i,None,last)
        y=self.sale(i,evt,last)
        assert y.cost==x.cost and y.end<=x.end and y.day==x.day
        return x,y


def paired(records,span,bootstrap=False):
    """Single-share effects. Positive means that an early sale helped."""
    n=len(records)
    out=dict(n=n)
    if n<10:return out
    t=np.array([e.t for r,e,x,y in records])
    k=np.array([r.k for r,e,x,y in records])
    values=np.array([[100*x.pnl,100*y.pnl,100*(e.paid-1),100*e.move,e.age,
            x.end-y.end,x.reason=='stop',x.reason=='target',x.reason=='break',
            y.reason=='review',y.end>e.t+1] for r,e,x,y in records],float)
    a,b,p,change,age,days,stop,goal,broken,completed,late=values.T
    q=b-a
    out.update(names=len(set(k)),dates=len(set(t)),keep=a.mean(),sell=b.mean(),diff=q.mean(),
        helped=100*np.mean(q>1.e-8),worse=100*np.mean(q< -1.e-8),mid=np.median(q),
        avoid=np.maximum(q,0).mean(),lose=np.minimum(q,0).mean(),
        keptWin=100*np.mean(a>0),soldWin=100*np.mean(b>0),openDelta=(b-p).mean(),
        price=p.mean(),today=change.mean(),age=age.mean(),saved=days.mean(),
        stop=100*stop.mean(),goal=100*goal.mean(),broken=broken.sum(),completed=completed.sum(),
        late=late.sum(),tailKeep=np.quantile(a,.05),tailSell=np.quantile(b,.05))
    if bootstrap:
        length=span[1]-span[0]+1
        counts=np.zeros((length,2))
        np.add.at(counts,t-span[0],np.column_stack((np.ones(n),q)))
        out.update(dateDiff=(counts[counts[:,0]>0,1]/counts[counts[:,0]>0,0]).mean())
        for block in (20,60):
            if length<block:continue
            draw=circular_sum(counts,block,4000,661491+block)
            ok=draw[:,0]>0
            if ok.mean()>.95:
                out['ci'+str(block)]=np.percentile(draw[ok,1]/draw[ok,0],[2.5,97.5])
        if len(set(t))>=5 and len(set(k))>=5:
            for ids,name in [(t,'date'),(k,'stock')]:
                _,j,c=np.unique(ids,return_inverse=True,return_counts=True)
                left=(q.sum()-np.bincount(j,weights=q))/(n-c)
                out[name+'Band']=[left.min(),left.max()]
    return out


def selected(paths,records,name,last):
    obs=[]
    for r in records:
        evt=paths.answers.get((name,r.i))
        if evt:obs.append((r,evt,*paths.effect(r.i,evt,last)))
    return obs


def held_ids(db,book):
    return {x.ix for x in book.trades if db.allowed[db.t[x.ix]]}


def reprice(paths,book,name,actual):
    """Use the very same funded trades, integer quantities and end date."""
    trades=[v for v in book.trades if paths.db.allowed[paths.db.t[v.ix]]]
    cover=set(v.ix for v in trades)
    assert len(cover)==len(trades)
    rsi=sum(v.proceeds-v.cost for v in book.trades if v.ix not in cover)
    rows=[]
    for v in trades:
        i=v.ix
        evt=paths.answers.get((name,i))
        x,y=paths.effect(i,evt,book.last)
        z=(x,y)[actual]
        assert abs(v.cost-z.cost*v.qty)<.01 and abs(v.proceeds-z.proceeds*v.qty)<.01
        rows.append([v.cost,(x.proceeds-x.cost)*v.qty,(y.proceeds-y.cost)*v.qty,
                     evt is not None and evt.t<book.last,y.end<x.end,x.end-y.end])
    cost,keep,sell,hit,early,saved=np.asarray(rows).T
    assert abs(book.nav[-1]-book.nav[0]-rsi-(keep,sell)[actual].sum())<.1
    return dict(n=len(cover),both=cover,volume=cost.sum(),a=keep.sum(),b=sell.sum(),
                alerted=hit.sum(),earlier=early.sum(),saved=saved.sum(),other=rsi)


def attribute(paths,basic,alternative,rule):
    a=reprice(paths,basic,rule,0)
    b=reprice(paths,alternative,rule,1)
    assert basic.nav[0]==alternative.nav[0]==1.e8
    x=shapley(*(v/1.e6 for v in (a['a'],a['b'],b['a'],b['b'],a['other'],b['other'])))
    return dict(origin=a['n'],active=b['n'],same=len(a['both']&b['both']),events=a['alerted'],
        earlier=a['earlier'],saved=a['saved'],onNew=b['alerted'],
        oldDirect=(a['b']-a['a'])/1.e6,newDirect=(b['b']-b['a'])/1.e6,
        perAmount=100*(a['b']-a['a'])/a['volume'],**x)


def account_set(paths,arm,modes,span,meta,pairs=(),curves=(),report=True,extra=None):
    """Fully recompute the cash book. Pairs are all drawn simultaneously."""
    db=paths.db
    books={}
    for name in modes:
        sources=[paths.order(name)]+([arm] if arm else [])
        u=simulate(db,sources,span,**(extra or {}))
        books[name]=u
        assert u.checks['unresolved']==0
        if report:
            stats=metrics(db,u,name in curves)
            stats['review']=sum(t.reason=='review' for t in u.trades)
            emit('rsHeldBook',mode=name,**meta,**stats)
    names=list(books)
    matrix=np.column_stack([np.log1p(r.series()) for r in books.values()])
    columns=[(x,'standard') for x in names if x!='standard']+list(pairs)
    for block in (20,60):
        for v in effects(matrix,books['standard'].length,names,columns,block,4000):
            if report:emit('rsHeldCI',**meta,block=block,**v)
    return books
