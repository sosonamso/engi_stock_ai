"""Decompose B orders using the prior-day queue before contention for cash."""
from dataclasses import dataclass,replace
import numpy as np
from ..data import HOLD,FEE
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.validation import circular_sum
from ..rebuild.book import TESTS
from .orders import Bid
from .statistics import period
from .ledger import Order,feed,compare,original,simulate
from .bplace import flatix,stop,WINDOWS


@dataclass
class Pnl:
    ix:np.ndarray
    t:np.ndarray
    fill:np.ndarray
    gain:np.ndarray
    hit:np.ndarray
    stop:np.ndarray
    days:np.ndarray
    mature:np.ndarray
    price:np.ndarray


def labels(db,pool,ix):
    """Evaluate a unit order. Include all offers, even skips and locks."""
    n=len(ix)
    t=db.t[ix]
    u=Pnl(ix,t,np.zeros(n,bool),np.zeros(n),np.zeros(n,bool),np.zeros(n,bool),
          np.zeros(n),t+HOLD<db.days,np.zeros(n))
    is_open=pool.y is None
    if not is_open:assert np.array_equal(pool.ids,ix)
    for j in np.flatnonzero(u.mature):
        k=ix[j]
        day=t[j]+1
        q=Order(pool,k if is_open else j,k,1,0.,day)
        lot=q.activate(db,day)
        if lot is None:continue
        u.fill[j]=True
        u.price[j]=lot.cost/(1.+FEE)
        for age in range(HOLD):
            sale=lot.update(day+age,False)
            if sale is None and age==HOLD-1:
                # Avoid any use of subsequent suspension or resumption data.
                # The B cash account can wait longer, so flag a lock as
                # impaired for the bounded-horizon diagnostic.
                lot.sell(lot.left,lot.mark*(1.-lot.costs.cut),day+age,True)
                from ..account import Trade
                sale=Trade(k,day,day+age,1,lot.cost,lot.proceeds,lot.peak,'lock')
            if sale:
                u.gain[j]=sale.pnl
                u.days[j]=age+1
                u.hit[j]=sale.reason=='target'
                u.stop[j]=sale.reason=='stop'
                break
        assert sale
    return u


def reconcile(db,pool,y):
    a,b=period(db,'all')
    r=simulate(db,[pool],(a,b))
    by={k:i for i,k in enumerate(y.ix)}
    differences=[abs(y.gain[by[s.ix]]-s.pnl) for s in r.trades
                 if y.mature[by[s.ix]] and s.end<s.day+HOLD and s.end<b]
    if differences:assert max(differences)<1.e-9
    return len(differences)


def paired(db,y,z,span,mask):
    a,b=span
    use=(y.t>=a)&(y.t+HOLD<=b)&mask
    if use.sum()<10:return dict(offers=use.sum())
    x=np.zeros((b-a+1,7))
    both=use&y.fill&z.fill
    missed=y.fill&~z.fill
    paid=np.where(y.fill&z.fill,z.gain-y.gain,0.)
    saved=np.where(missed,-y.gain,0.)
    other=np.where(~y.fill&z.fill,z.gain,0.)
    delta=z.gain-y.gain
    np.testing.assert_allclose(paid+saved+other,delta,rtol=0,atol=1.e-12)
    np.add.at(x,y.t[use]-a,np.column_stack([np.ones(use.sum()),100*y.gain[use],100*z.gain[use],
              100*paid[use],100*saved[use],100*other[use],100*delta[use]]))
    n,base,stop,paid0,saved0,other0,change=x.sum(0)
    metrics=dict(offers=n,opened=(y.fill&use).sum(),filled=(z.fill&use).sum(),
                 dates=(x[:,0]>0).sum(),both=both.sum(),skipped=(use&missed).sum(),
                 evOpen=base/n,evStop=stop/n,delta=change/n,costBoth=paid0/n,saved=saved0/n,
                 extra=other0/n)
    for k,data,yes in [('bothOpen',y,both),('bothStop',z,both),('skippedOpen',y,use&missed),
                       ('accepted',z,use&z.fill)]:
        if yes.sum()<10:continue
        r=data.gain[yes]
        metrics[k]=dict(n=yes.sum(),ev=r.mean()*100,win=(r>0).mean()*100,
                        hold=data.days[yes].mean(),goal=data.hit[yes].mean()*100,
                        stop=data.stop[yes].mean()*100)
    if both.sum()>=10:metrics['premium']=100*(z.price[both]/y.price[both]-1.).mean()
    for block in (20,60):
        draw=circular_sum(x,block,3000,52743+block)
        good=draw[:,0]>0
        if good.mean()<.975:continue
        av=draw[good,1:]/draw[good,:1]
        metrics['ci'+str(block)]=np.percentile(av,[2.5,97.5],axis=0)
    return metrics


def lags(db,sub,group):
    ix=flatix(sub)
    anchor=original(db,sub)
    orders=stop(db,ix)
    broad=stop(db,ix,Bid('plus1',proof='touch'))
    y=labels(db,anchor,ix)
    z=labels(db,orders,ix)
    v=labels(db,broad,ix)
    for k,source,hist in (('B',anchor,y),('through',orders,z),('touch',broad,v)):
        n=reconcile(db,source,hist)
        emit('rsMatch',group=group,mode=k,n=n)
    rank=np.array([k+1 for row in sub for k,j in enumerate(row)])
    flags={'all':np.ones(len(ix),bool),'first':rank<=3,'later':rank>3,'low':db.x[ix,32]<=.035,
           'high':db.x[ix,32]>.035,'healthy':db.breadth[y.t,1]>=.5,'fragile':db.breadth[y.t,1]<.5}
    for p in WINDOWS:
        for k,m in flags.items():
            if k!='all' and p not in ('all','test'):continue
            for tag,h in [('through',z),('touch',v)]:
                emit('rsCause',period=p,group=group,rule=k,mode=tag,**paired(db,y,h,period(db,p),m))
    # Hold the gap limit and the conditions on slots fixed.
    equal=stop(db,ix,Bid('open',ceiling=.02515))
    peers={'B':[anchor],'one':[orders],'closeCap':[equal],'touch':[broad]}
    for n in (1,2,3,5):
        for k,x in [('B',anchor),('one',orders)]:
            peers[k+str(n)]=[replace(x,daily=n)]
            peers[k+'top'+str(n)]=[replace(x,queue=[row[:n] for row in x.queue])]
    compare(db,peers,('all','hist','test','follow'),'simplify',group=group,control='B',
            pairs=[('one','closeCap'),('one1','B1'),('one3','B3'),('one5','B5')])


def study(db):
    top=prepare(db)
    for label,grid in (('ten',top),('eight',low_atr(db,top))):
        lags(db,grid,label)
