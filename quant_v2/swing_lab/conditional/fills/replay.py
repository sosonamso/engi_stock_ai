"""Offline replay on the intersection of sealed B orders and verified minutes."""
from dataclasses import replace
from collections import Counter
import traceback
import numpy as np
from ...account import Lot,BASE
from ...data import O,C,RAW,FEE,HOLD
from ...evaluate import emit
from ..ledger import simulate,Order
from ..orders import Bid
from ..opportunity import labels
from .execution import changes,candles,plan,rise,source
from .micro import settle,tape,settings
from .panelstats import report
from .recent import database,folder
from .venues import gather


class Partial:
    def __init__(self,parts):
        self.parts=parts
        self.counts=Counter()

    def __call__(self,order,db,t,bar):
        s,j=order.source,order.j
        x=s.y.start
        r=settle(self.parts[j],order.qty)
        if not r.qty:return None
        self.counts.update(partial=int(r.qty<r.ordered),ordered=r.ordered,received=r.qty)
        b=bar.copy()
        b[RAW],b[O]=r.price,r.price/x.ratio[j]
        lot=Lot(db,order.ix,t,b,r.qty,BASE,s.classic.costs)
        lot.cost=r.spent*(1+FEE)
        lot.late=True
        return lot


def route(a,cases,window):
    x=a.base
    pieces=[]
    prices=np.zeros(len(x.ix))
    for j,k in enumerate(x.ix):
        c=cases.get(k)
        parts=()
        if c:
            e=c.signal(a.bid)
            assert e.goal==x.price[j] and e.cap==x.cap[j]
            parts=tape(c.d,e,window)[1]
            if parts:prices[j]=parts[0].price
        pieces.append(parts)
    fill=changes(x,prices>0,prices,True,False)
    return replace(source(a,fill),on_fill=Partial(pieces))


def comparable(a,valid):
    x=a.base
    z=candles(a.db,x)
    ceiling=x.base*1.05
    paid=z.op*(1.+a.terms.costs.slip)
    cap=ceiling*(1.+a.terms.costs.slip)
    o=changes(x,valid&z.good&(z.op<=ceiling+1.e-7),paid,False,True,cap=cap,
              reserve=cap*(1+FEE),price=np.zeros(len(x.ix)))
    def common(v):
        return changes(v,v.fill&valid,v.raw,v.late,v.atgap)
    return dict(B=source(a,o,'mark','none'),proof=source(a,common(x),'mark','none'),
                touch=source(a,common(rise(a))))


def account(db,cases,key):
    usable={c.ix:c for c in cases if key in c.flags}
    if len(usable)<10:return
    start=min(db.t[list(usable)])
    last=db.days-1
    tr=[r if db.allowed[t] else [] for t,r in enumerate(db.top)]
    a=plan(db,tr,'regular')
    mask=np.isin(a.ix,list(usable))
    n=((db.t[a.ix]>=start)&(db.t[a.ix]<last)).sum()
    refs=comparable(a,mask)
    refs['whole']=a.opening
    assert mask.sum()==len(usable)
    for name,w in settings().items():
        refs[name]=route(a,usable,w)
    for name,s in refs.items():
        r=simulate(db,[s],(start,last))
        m=r.metrics()
        info=dict(group=key,mode=name,n=m['n'],available=len(usable),possible=n,
            start=db.dates[start],last=db.dates[last],firstEntry=db.dates[start+1],
            sessions=last-start,offered=r.offered,complete=m['n']-m['end'],forced=m['end'])
        if isinstance(s.on_fill,Partial):info['partial']=s.on_fill.counts['partial']
        if m['n']>=10:
            info.update({k:m[k] for k in ('dd','total','win','avg','worst','exposure','target','stop','time')})
        emit('rsVenueBook',**info)
    if key=='pass':
        for name,s in refs.items():
            if name=='whole':continue
            # The order-size test uses the actual per-rank cash budget.
            # Only keep orders with a complete 20-session opportunity.
            returns=[]
            full=[]
            for j in np.flatnonzero(mask&(a.base.t+HOLD<=last)):
                ix=a.ix[j]
                c=usable[ix]
                pre=s.y.start
                qty=int(c.budget//pre.reserve[j])
                if not qty:
                    returns.append(0.)
                    continue
                day=int(a.base.t[j])+1
                o=Order(s,j,ix,qty,c.budget,day)
                lot=o.activate(db,day)
                if lot is None:
                    returns.append(0.)
                    continue
                assert lot.cost<=c.budget+.01
                for k in range(HOLD):
                    sale=lot.update(day+k,k==HOLD-1)
                    if sale:break
                assert sale
                returns.append((sale.proceeds-sale.cost)/c.budget)
                full.append(sale.pnl)
            z=dict(mode=name,n=len(returns),filled=len(full))
            if len(full)>=10:z.update(ev=100*np.mean(returns),avg=100*np.mean(full),
                                      win=100*np.mean(np.array(full)>0))
            emit('rsVenueMature',**z)


def run():
    root=folder()
    db=database(root/'session.npz')
    public,book=gather(root,db)
    for z in [public,book]:
        if not z:continue
        print('MINUTE_WINDOW',min(c.d.key for c in z),max(c.d.key for c in z),len(z),flush=True)
    report(public,('sample','week','volume'))
    report(book,('rank','pass','strict','three','others','off','added','timely'))
    from .validation import follow
    follow(db,book,('rank','pass','off','strict'))
    follow(db,public,('sample','volume'))
    for key in ('pass','strict'):account(db,book,key)
    from .basis import audit
    from .parity import parity
    from .intraday import breakout
    audit(root,db)
    parity(db,book)
    breakout(db,public)
    print('LAB_COMPLETE nh_bars',flush=True)


if __name__=='__main__':
    try:run()
    except Exception as exc:
        print('NH_BARS_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
