"""Paper ETF targets known at T, booked in raw won at T+1. No broker code."""
from types import SimpleNamespace
import numpy as np
from ...data import FEE
from .market_index import snapshot

SPLIT=np.array([.5,.5])
ISSUE=np.array([1.,0.])
Q=np.array([0.,1.])
KIND=('hold200','hold150','hold','reserve','gate','gate200','gate150','smooth','mirror','wider','combo','zone')


def targets(active,w,u,z):
    """All arrays end at and include the initial and terminal decision closes.
    Only the T=first through T=last-1 rows can generate a next-opening order.
    """
    if len(u)!=len(w) or len(z)!=len(w) or len(active)!=len(w)+19:raise ValueError('window')
    full=np.ones((len(w),2))
    on=np.asarray(active[19:],float)[:,None]
    smooth=np.lib.stride_tricks.sliding_window_view(np.asarray(active,float),20).mean(1)[:,None]
    return dict(hold200=(full*ISSUE,True,0.),hold150=(full*Q,True,0.),hold=(full*SPLIT,True,0.),
        reserve=(full*SPLIT*.5,True,0.),gate=(on*SPLIT,True,0.),gate200=(on*ISSUE,True,0.),
        gate150=(on*Q,True,0.),smooth=(smooth*SPLIT,False,0.),
        mirror=(w,False,0.),wider=(w,False,.05),combo=(u,False,0.),zone=(z,False,0.))


def open_series(data):
    price=data[:,:,3]
    d=data[:,:,0]
    amount=price*data[:,:,4]
    avg=np.lib.stride_tricks.sliding_window_view(amount,20,axis=0).mean(2)
    return SimpleNamespace(o=d[19:],c=price[19:],bound=avg*.005,ao=data[19:,:,5],ac=data[19:,:,8])


def ideal(o,c,w,wait=True):
    """Frictionless fraction-of-NAV target. Ex-ante weights but exact opening
    rebalancing is a diagnostic. Previous weights drift from the previous
    open to the decision close before the overnight return.
    """
    if o.shape!=c.shape or w.shape!=c.shape:raise ValueError('path')
    if not wait:return np.sum((c[1:]/c[:-1]-1)*w[:-1],1)
    intraday=c[1:]/o[1:]-1.
    day=(intraday*w[:-1]).sum(axis=1)
    after=w[:-1]*(1+intraday)/(1+day[:,None])
    prior=np.vstack([np.zeros(2),after[:-1]])
    gap=((o[1:]/c[:-1]-1)*prior).sum(axis=1)
    return (1.+gap)*(1.+day)-1.


def reserve(now,qty,cash,amount,bound,participation):
    """Prior-close targets in won. No re-use of sale proceeds on the same date."""
    mark=qty*now
    wanted=amount-mark
    sell=np.minimum(qty,np.floor(np.maximum(-wanted,0.)/now+1.e-9)).astype(int)
    wish=np.maximum(wanted,0.)
    cap=np.floor(now*1.05/5.+1.e-8)*5.
    reserve=cap*(1.+FEE)
    desired=wish.sum()
    if desired>cash:wish*=cash/desired
    available=wish if not participation else np.minimum(wish,bound)
    buy=np.floor(available/reserve+1.e-10).astype(int)
    assert np.all(sell*buy==0) and np.dot(reserve,buy)<=cash+.0001
    return sell,buy,cap


def execute(q,args,h,slip=.001,capital=1.e8,participation=True,payments=None):
    w,fixed,band=args
    if (w.shape!=q.o.shape or np.any(w<0.) or not np.isfinite(w).all() or
        np.max(w.sum(1))>1.+1.e-8 or len(w)<2):raise ValueError('weights')
    qty=np.zeros(2,dtype=int)
    cash=float(capital)
    v=[cash]
    out=np.zeros(2)
    fees=turn=exposure=0.
    filled=exits=missed=0
    mincash=cash
    spent=0.
    predecessor=np.zeros(2)
    for i in range(1,len(w)):
        t=i-1
        now=q.c[t]
        target=w[t]
        current=qty*now
        if fixed:
            # Only deploy on a switch or while the original budget has
            # not yet been spent. Do not rebalance surviving allocations.
            if not np.array_equal(predecessor,target) or not t:
                out=target*v[-1]
            amount=np.where(target>0,current+out,0.)
            predecessor=target
        else:
            desired=v[-1]*target
            amount=np.where(np.abs(current-desired)>=band*v[-1],desired,current)
        sell,buy,cap=reserve(now,qty,cash,amount,q.bound[t],participation)
        raw=q.o[i]
        ok=raw*(1.+slip)<=cap+.0000001
        missed+=int(((~ok)&(buy>0)).sum())
        buy=buy*ok
        cost=buy*raw*(1.+slip)*(1.+FEE)
        earned=sell*raw*(1.-slip)*(1.-FEE)
        if fixed:out=np.maximum(0,out-cost)
        cash-=cost.sum()
        assert cash>=-.01 and (sell<=qty).all()
        mincash=min(mincash,cash)
        cash+=earned.sum()
        claim=0.
        if payments is not None:
            released,claim=payments.after_close(i,qty)
            cash+=released
        qty=qty+buy-sell
        fees+=cost.sum()-earned.sum()+np.dot(sell-buy,raw)
        turn+=np.dot(sell+buy,raw)
        filled+=int((buy>0).sum())
        exits+=int((sell>0).sum())
        mincash=min(mincash,cash)
        spent+=cost.sum()
        close=q.c[i]
        if i==len(w)-1:
            last=np.dot(qty,close)
            cash+=last*(1-slip)*(1-FEE)
            turn+=last
            fees+=last*(1-(1-slip)*(1-FEE))
            exits+=int((qty>0).sum())
            qty[:]=0
        value=cash+claim+np.dot(qty,close)
        v.append(value)
        exposure+=1.-(cash+claim)/value
    assert fees>=-.01 and mincash>=-.01 and np.min(v)>0 and not np.any(qty)
    series=np.array(v[1:])/v[:-1]-1.
    audit=dict(orders=filled+missed,fills=filled,exits=exits,miss=missed,paid=100*spent/capital,
        cost=100*fees/capital,turnover=turn/capital/h,exposure=100*exposure/(len(w)-1),minCash=mincash)
    if payments is not None:audit.update(payments.reconcile())
    return SimpleNamespace(nav=np.array(v),x=series,stats={**audit,**snapshot(series,h)})
