"""Separate order activation from the reference price used to manage a lot.

Only the activation model sees entry-day OHLC. It cannot change priority,
seats, the prior close limit or the capital already reserved.
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
import numpy as np
from ...data import O,C,H,L,RAW,SEG,FEE
from ...account import Lot,BASE
from ...rebuild.book import TESTS
from ..orders import Bid,execute,snap,modern_flags
from ..ledger import feed,original
from ..display import caps
from ..features import features
from ..breadth import market
from ..combination import recovery
from ..bplace import flatix


def recovery_arms(db):
    f=features(db)
    v=market(db,f,f.rsi5)
    ix=np.flatnonzero(f.only&f.rsi5)
    return {k:recovery(db,f,v,ix,k)['ten'] for k in ('regular','hard')}


def plan(db,top,tag):
    terms=TESTS['strict' if tag=='regular' else 'capped']
    _,weights=caps(db,top)
    ix=flatix(top)
    opening=original(db,top,classic=terms,cap=weights)
    b=Bid('plus1',slip=terms.costs.slip,cross=terms.costs.through)
    return SimpleNamespace(db=db,terms=terms,ix=ix,opening=opening,
                           bid=b,weights=weights[ix],base=execute(db,ix,b))


def candles(db,x):
    day=x.t+1
    bar=db.tape[db.lut[np.minimum(day,db.days-1),x.sid]]
    factor=x.ratio
    op=bar[:,RAW]
    hi,lo,cl=[np.round(bar[:,i]*factor,5) for i in (H,L,C)]
    live=(day<db.days)&(bar[:,SEG]==x.seg)&(op>0)&np.isclose(op,bar[:,O]*factor,atol=0.,rtol=1.e-6)
    return SimpleNamespace(u=day,op=op,hi=hi,lo=lo,cl=cl,good=live,modern=modern_flags(db,day))


def changes(x,ok,paid,late,gap,reason='inactive',**extra):
    ok=np.asarray(ok,bool)
    assert x.wait==1
    cap=extra.get('cap',x.cap)
    assert np.all((paid[ok]>0)&(paid[ok]<=cap[ok]+1.e-7))
    cancel=np.where(ok,'',reason).astype('U12')
    return replace(x,day=np.where(ok,x.t+1,-1),raw=np.where(ok,paid,0.),
                   late=ok&late,atgap=gap&ok,rested=np.zeros_like(ok),
                   cancel=cancel,closed=x.t+1,**extra)


def rise(a,*,chase=None,slip=None,steps=0,style='touch',where='both'):
    """Touch = buy reversals too. Proof = require the modelled slippage
    print. Fade = stress cases with reversion through the cap after a gap.
    Never post a higher paid price than the high, even in a cost stress.
    """
    if chase is not None and chase<0:raise ValueError('chase')
    x=a.base if chase is None else execute(a.db,a.ix,replace(a.bid,chase=chase))
    z=candles(a.db,x)
    if steps<0 or (slip is not None and slip<0):raise ValueError('cost')
    gap=z.op>=x.price
    start=np.maximum(z.op,x.price)
    requested=start
    for _ in range(steps):
        requested=snap(requested,x.board,z.modern,'above')
    cost=a.bid.slip if slip is None else slip
    requested=np.maximum(requested,snap(start*(1+cost),x.board,z.modern))
    reach=z.hi>=x.price-1.e-7
    live=z.good&(z.hi>z.lo)&(x.price<=x.cap)&reach
    in_band=z.op<=x.cap
    retreat=np.zeros(len(live),bool)
    attainable=snap(z.hi,x.board,z.modern,'down')
    if style=='proof':
        live&=in_band&(requested<=x.cap)&(requested<=z.hi+1.e-7)&(gap|(z.hi>=x.price*(1+a.bid.cross)-1.e-7))
        paid=requested
    elif style in ('touch','full','fade','ioc'):
        if style=='fade':
            retreat=~in_band&(z.lo<=x.cap*(1-a.bid.cross)+1.e-7)
        live&=in_band|retreat
        if style=='ioc':live&=requested<=x.cap
        paid=np.minimum(attainable,np.minimum(x.cap,requested) if style!='full' else x.cap)
        live&=(paid>=x.price)&(paid>=z.lo-1.e-7)
    else:raise ValueError('activation')
    if where=='later':live&=~gap
    elif where=='opening':live&=gap
    elif where!='both':raise ValueError('window')
    return changes(x,live,paid,~gap|retreat,gap)


def bid_limit(a,discount=.01,*,touch=False,atr=0.):
    """T-close resting limit. Preset maximum is rounded down. At an
    opening auction at or below the limit, require a lower print or cross
    for queue priority unless touch is requested. A trade-through pays
    at most the cap and never uses a low as an achievable entry price.
    """
    if min(discount,atr)<0 or discount>=.30 or (discount and atr):raise ValueError('discount')
    x=a.base
    z=candles(a.db,x)
    pct=discount+atr*a.db.x[a.ix,32]
    cap=snap(x.base*(1.-pct),x.board,z.modern,'down')
    cross=0. if touch else a.bid.cross
    live=z.good&(cap>0)&(z.hi>z.lo)&(z.lo<=cap*(1-cross)+1.e-7)
    auction=z.op<=cap
    paid=np.where(auction,np.minimum(cap,snap(z.op*(1+a.bid.slip),x.board,z.modern)),cap)
    paid=np.minimum(paid,snap(z.hi,x.board,z.modern,'down'))
    live&=(paid>=z.lo-1.e-7)&(paid>0)
    return changes(x,live,paid,~auction,auction,price=np.zeros_like(cap),cap=cap,reserve=cap*(1+FEE))


@dataclass(frozen=True)
class FillLot:
    reference: str='paid'
    postpone: str='all'

    def __call__(self,order,db,t,bar):
        s,j=order.source,order.j
        x=s.y.start
        if self.reference=='paid':ref=x.raw[j]
        elif self.reference=='mark':ref=max(x.price[j],bar[RAW])
        else:raise ValueError('reference')
        b=bar.copy()
        b[RAW],b[O]=ref,ref/x.ratio[j]
        lot=Lot(db,order.ix,t,b,order.qty,BASE,s.classic.costs)
        lot.cost=order.qty*x.raw[j]*(1+FEE)
        if self.postpone not in ('all','later','none'):raise ValueError('exit')
        lot.late=self.postpone=='all' or (self.postpone=='later' and bool(x.late[j]))
        return lot


def source(a,x,reference='paid',postpone='all'):
    """Do not let a rejection remove a T offer from the queue."""
    return replace(feed(a.db,SimpleNamespace(start=x),tag='B',classic=a.terms,cap=a.weights),
                   on_fill=FillLot(reference,postpone))


def bundle(entries,arm):
    return {k:[v,arm] for k,v in entries.items()}
