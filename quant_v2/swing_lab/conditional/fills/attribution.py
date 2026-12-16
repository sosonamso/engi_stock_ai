"""Symmetric attribution of two real cash simulations.

Repricing a frozen list of submitted tickets is NOT a tradeable account.
Alternative exits can overlap the frozen parent's next order. Repricing
is used only to distinguish entry and queue/size effects, and has to
reconcile to both real accounts, including unfilled orders and recovery.
"""
from dataclasses import dataclass,replace
import numpy as np
from ...data import FEE,O,C,RAW
from ...evaluate import emit
from ...shortlist import prepare
from ...rebuild.validation import circular_sum
from ..statistics import period
from ..ledger import Order,simulate
from .execution import plan,rise,source,recovery_arms
from .friction import PERIODS


@dataclass(frozen=True)
class Entry:
    ix:int
    qty:int
    cost:float=0.
    pnl:float=0.
    duration:int=0


def resolve(db,s,ix,j,budget,last):
    t=db.t[ix]
    if s.at_open(j):
        q=db.tape[db.lut[t,db.sid[ix]]]
        per=q[C]*(1+s.classic.ceiling)*q[RAW]/q[O]*(1+s.classic.costs.slip)*(1+FEE)
    else:per=s.y.start.reserve[j]
    qty=int(budget/per)
    if not qty:return Entry(ix,0)
    o=Order(s,j,ix,qty,qty*per,t+1)
    lot=o.activate(db,t+1)
    if lot is None:return Entry(ix,qty)
    assert lot.cost<=o.reserve+.01
    for day in range(t+1,last+1):
        sale=lot.update(day,day==last)
        if sale:
            return Entry(ix,qty,sale.cost,sale.proceeds-sale.cost,day-t)
    raise ValueError('open position')


def serial(db,a,other,span,arm,use):
    queue=[]
    pool=[a.opening,other]
    ref=[pool[use]]+([arm] if arm else [])
    r=simulate(db,ref,span,journal=queue)
    ix={k:i for i,k in enumerate(a.ix)}
    result={t.ix:t for t in r.trades}
    assert len(result)==len(r.trades) and len(queue)==r.offered
    cash=0.
    rows=[]
    for component,k,qty,reserve,amount,nav in queue:
        if component=='rsi':
            if k in result:cash+=result[k].proceeds-result[k].cost
            continue
        offers=[resolve(db,pool[n],k,j,amount,span[1]) for n,j in enumerate([k,ix[k]])]
        item=offers[use]
        assert item.qty==qty
        assert (k in result)==(item.cost>0)
        if k in result:
            trade=result[k]
            assert abs(trade.cost-item.cost)<.01 and abs((trade.proceeds-trade.cost)-item.pnl)<.01
        u,v=offers
        rows.append([k,db.t[k],amount,nav,u.cost,v.cost,u.pnl,v.pnl,u.duration,v.duration])
    cols=np.array(rows,float).T
    assert len(set(cols[0]))==len(rows)
    assert abs(cols[6+use].sum()+cash-(r.nav[-1]-r.nav[0]))<.1
    return cols,cash,r


def digest(x,span):
    j,t,d,n,xc,yc,a,b,dx,dy=x
    both=(xc>0)&(yc>0)
    passby=(xc>0)&(yc==0)
    extra=(xc==0)&(yc>0)
    gross=d.sum()
    assert gross>0
    eps=100*(b-a).sum()/gross
    q=dict(offers=len(j),names=len(np.unique(j)),dates=len(set(t)),budget=gross/1.e6,
           opening=(xc>0).sum(),delayed=(yc>0).sum(),both=both.sum(),skipped=passby.sum(),
           more=extra.sum(),leftDays=dx.sum(),rightDays=dy.sum(),leftTurn=xc.sum()/1.e6,
           rightTurn=yc.sum()/1.e6,open=100*a.sum()/gross,wait=100*b.sum()/gross,
           delta=eps,direct=(b-a).sum()/1.e6,bothEffect=(b-a)[both].sum()/1.e6,
           skipEffect=-a[passby].sum()/1.e6,extraEffect=b[extra].sum()/1.e6,
           neutral=100*((b-a)/n).sum(),simple=100*((b-a)/d).mean())
    assert abs(q['bothEffect']+q['skipEffect']+q['extraEffect']-q['direct'])<1.e-6
    y=np.zeros((span[1]-span[0]+1,2))
    np.add.at(y,t.astype(int)-span[0],np.column_stack([d,100*(b-a)]))
    for block in (20,60):
        if len(y)<block:continue
        draw=circular_sum(y,block,4000,7614+block)
        ok=draw[:,0]>0
        if ok.mean()>=.95:q['ci'+str(block)]=np.percentile(draw[ok,1]/draw[ok,0],[2.5,97.5])
    return q


def shapley(aa,ab,ba,bb,ra,rb):
    """All six inputs are P&L in the same currency. First letter queue."""
    order=((ab-aa)+(bb-ba))/2
    path=((ba-aa)+(bb-ab))/2
    recovery=rb-ra
    diff=(bb+rb)-(aa+ra)
    assert abs(order+path+recovery-diff)<1.e-5
    return dict(order=order,path=path,recovery=recovery,delta=diff)


def detail(db,a,v,p,arm,key):
    span=period(db,p)
    tag='combo' if arm else 'solo'
    dims=dict(group=key,overlay=tag,period=p)
    left,la,ra=serial(db,a,v,span,arm,0)
    right,lb,rb=serial(db,a,v,span,arm,1)
    b0=ra.nav[0]
    assert b0==rb.nav[0]==1.e8
    for name,q in [('open',left),('wait',right)]:
        rec=digest(q,span)
        rec['names']=len(set(db.sid[q[0].astype(int)]))
        emit('rsLocked',parent=name,**dims,**rec)
    aa,ab=left[6:8].sum(1)/1.e6
    ba,bb=right[6:8].sum(1)/1.e6
    la,lb=la/1.e6,lb/1.e6
    parts=shapley(aa,ab,ba,bb,la,lb)
    m=ra.metrics()
    h=rb.metrics()
    assert abs(h['total']-m['total']-parts['delta'])<1.e-6
    emit('rsAllocate',**dims,**parts,aa=aa,ab=ab,ba=ba,bb=bb,la=la,lb=lb,
         same=len(set(left[0])&set(right[0])),original=m['total'],candidate=h['total'],
         openMDD=m['dd'],waitMDD=h['dd'],openCAGR=m['cagr'],waitCAGR=h['cagr'],
         firstOrder=ab-aa,otherOrder=bb-ba)


def study(db):
    top=prepare(db)
    for tag,arm in recovery_arms(db).items():
        a=plan(db,top,tag)
        v=source(a,rise(a))
        for p in PERIODS:
            detail(db,a,v,p,replace(arm,daily=2),tag)
            detail(db,a,v,p,None,tag)
        from .protect import experiment
        experiment(a,replace(arm,daily=2),tag)
