"""Prior-close cash commitment, staggered entry and cost assumptions."""
from dataclasses import dataclass,replace
import numpy as np
from ...account import Lot,BASE
from ...data import RAW,O,FEE
from ...shortlist import prepare
from ...evaluate import emit
from ..ledger import compare,simulate
from ..statistics import period
from ..opportunity import labels
from .execution import plan,source,changes,candles,rise,recovery_arms,bundle
from .friction import PERIODS


@dataclass
class Entry:
    first:float       # fraction reserved for the opening
    participation:float
    after:object
    allow_early:bool=False

    def __post_init__(self):
        if not 0<=self.first<=1 or not 0<self.participation<=1:raise ValueError('weights')
        self.orders=self.first_only=self.both=self.later_only=0
        self.cash=self.used=0.

    def __call__(self,order,db,t,bar):
        s,j=order.source,order.j
        x=s.y.start
        # All quantities are set before the open. Fractional shares are
        # never bought. A canceled leg is not reallocated to the other leg.
        k=int(order.qty*self.first)
        n=int((order.qty-k)*self.participation) if self.after.fill[j] else 0
        if not (k or n):return None
        purchase=k*bar[RAW]*(1.+s.classic.costs.slip)+n*self.after.raw[j]
        pay=purchase/(k+n)
        b=bar.copy()
        b[RAW],b[O]=pay,pay/x.ratio[j]
        lot=Lot(db,order.ix,t,b,k+n,BASE,s.classic.costs)
        lot.cost=purchase*(1.+FEE)
        lot.late=not self.allow_early or bool(n)
        assert lot.cost<=order.reserve+.01
        self.orders+=1
        self.first_only+=int(not n)
        self.later_only+=int(not k)
        self.both+=int(bool(k and n))
        self.cash+=order.reserve
        self.used+=lot.cost
        return lot


def stagger(a,after,first=.50,participation=1.,early=False):
    """If any portion is scheduled for the opening, reserve every share
    against the more expensive of the two limits. A second leg is never
    placed on a different day. Opening-only and two-leg positions share a
    single paid-cost basis and a single exit."""
    x=a.base
    p=candles(a.db,x)
    bound=x.base*1.05
    ok=p.good&(p.op<=bound+1.e-7)
    if np.any(after.fill&~ok):raise ValueError('after without prior eligibility')
    if first:
        cap=np.maximum(bound*(1+a.terms.costs.slip),after.cap)
        q=changes(x,ok,p.op*(1+a.terms.costs.slip),False,True,
                  cap=cap,reserve=cap*(1+FEE),price=np.zeros(len(p.op)))
    else:q=after
    s=replace(source(a,q),on_fill=Entry(first,participation,after,early))
    return s


def trials(a):
    after=rise(a)
    q=dict(B=a.opening,live=source(a,after),old=source(a,a.base,'mark','none'))
    for weight in (0,.25,.5,.75,1.):
        q['open%02d'%round(weight*100)]=stagger(a,after,weight)
    q['halfEarly']=stagger(a,after,.5,early=True)
    q['Bpaid']=stagger(a,after,1.,early=True)
    q['halfLater']=stagger(a,rise(a,where='later'),.5)
    q['halfProof']=stagger(a,a.base,.5)
    for part in (.25,.50,.75):
        q['take%d'%round(part*100)]=stagger(a,after,0.,part)
        q['add%d'%round(part*100)]=stagger(a,after,.50,part)
    return q


def price_grid(a):
    for extra in (0,5,10,15,20,25,30,40,50,75,100,150):
        for manner in ('touch','proof','ioc'):
            yield manner,extra,source(a,rise(a,slip=a.bid.slip+extra/10000,style=manner))
    # Tick and percentage costs are alternative assumptions.
    for step in (0,1,2,3,4,5,8):
        yield 'ticks',step,source(a,rise(a,slip=0.,steps=step))
    for basis in (0,10,25,50,75,100,125,150,175,200,250,300):
        for manner in ('touch','ioc','fade'):
            yield 'band'+manner,basis,source(a,rise(a,chase=basis/10000,style=manner))


def price_study(a,arm):
    db=a.db
    hold=a.base
    ref=np.maximum(candles(db,hold).op,hold.price)
    spans=('all','old','prior','test',('20260101','20261214'))
    for kind,amount,candidate in price_grid(a):
        x=candidate.y.start
        for p in spans:
            span=period(db,p)
            use=(x.t>=span[0])&(x.t<span[1])
            traded=use&x.fill
            bps=10000*(x.raw[traded]/ref[traded]-1.)
            r=simulate(db,[candidate,arm],span)
            m=r.metrics()
            emit('rsGrid',mode=kind,level=amount,period=p,n=m['n'],offers=use.sum(),
                 active=traded.sum(),old=(use&hold.fill).sum(),cap=(traded&(x.raw==x.cap)).sum(),
                 drag=bps.mean() if len(bps)>=10 else None,
                 **{k:m[k] for k in ('total','cagr','dd','win','avg','exposure','worst','pf','offered')})


def study(db):
    top=prepare(db)
    for tag,arm in recovery_arms(db).items():
        a=plan(db,top,tag)
        arm=replace(arm,daily=2)
        table=trials(a)
        for p in ('all','test'):
            span=period(db,p)
            v=simulate(db,[table['live'],arm],span)
            z=simulate(db,[table['open00'],arm],span)
            np.testing.assert_allclose(v.nav,z.nav,atol=.01,rtol=1.e-9)
            for name in ('open25','open50','open75','take50','add50'):
                s=table[name]
                e=replace(s.on_fill)
                r=simulate(db,[replace(s,on_fill=e),arm],span)
                assert r.checks['counts']['B']==e.orders==e.first_only+e.both+e.later_only
                emit('rsPortions',mode=name,group=tag,period=p,n=e.orders,first=e.first_only,
                     both=e.both,second=e.later_only,spent=100*e.used/e.cash)
        book=bundle(table,arm)
        book.update({n+'Solo':[table[n]] for n in ('B','live','open50','Bpaid')})
        compare(db,book,PERIODS,'stagger',group=tag,control='B',
                pairs=[('open50','live'),('open50','open100'),('open50Solo','BSolo'),
                       ('open50Solo','liveSolo'),('open50','Bpaid')],
                curve=('open50','open100','live'))
        if tag=='regular':price_study(a,arm)
