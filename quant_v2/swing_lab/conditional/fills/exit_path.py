"""Match two completed hypothetical books without using results for admission."""
from dataclasses import replace
import numpy as np

from ..ledger import simulate
from .contest import paths
from .release_lots import After,blocked
from .deployment import capacity

NAMES=('solo','pause','shared','defer')
EFFECTS=('solo','shared','interaction')
MATRIX=np.array([[-1,1,0,0],[0,0,-1,1],[1,-1,-1,1]],float)
# For joining: only one stock and date are possible at each panel key.
def match(a,b,scale):
    if not np.isfinite(scale) or scale<=0:raise ValueError('capital')
    left={z.ix:z for z in a}
    right={z.ix:z for z in b}
    if len(left)!=len(a) or len(right)!=len(b):raise ValueError('nonunique fill key')
    same=sorted(left.keys()&right.keys())
    dropped=sorted(left.keys()-right.keys())
    added=sorted(right.keys()-left.keys())
    def pnl(v):return (v.proceeds-v.cost)*scale
    def diff(x,y):
        if (x.day,x.end,x.reason)!=(y.day,y.end,y.reason):raise ValueError('changed exit')
        if min(x.qty,y.qty)<1:raise ValueError('no quantity')
        for p,q in ((x.cost,y.cost),(x.proceeds,y.proceeds)):
            if not np.isclose(p/x.qty,q/y.qty,atol=1.e-6,rtol=1.e-10):
                raise ValueError('changed value per unit')
        return pnl(y)-pnl(x)
    lost=np.asarray([-pnl(left[i]) for i in dropped])
    new=np.asarray([pnl(right[i]) for i in added])
    units=np.asarray([diff(left[i],right[i]) for i in same])
    events=[left[i] for i in dropped]+[right[i] for i in added]+[left[i] for i in same]
    delta=np.concatenate([lost,new,units])
    failed=np.asarray([q.reason=='break' for q in events],bool)
    size=sum(left[i].qty!=right[i].qty for i in same)
    change=sum(map(pnl,b))-sum(map(pnl,a))
    assert abs(change-delta.sum())<.000001
    assert len(delta)==len(events)
    summary=dict(n0=len(a),n1=len(b),both=len(same),left=len(dropped),right=len(added),
        resized=size,broken=failed.sum(),moved=(np.abs(delta)>1.e-10).sum())
    if min(len(a),len(b))>=10:
        summary.update(total=change,prior=sum(map(pnl,a)),after=sum(map(pnl,b)))
        if min(len(dropped),len(added),size)>=10:
            summary.update(lost=lost.sum(),extra=new.sum(),resizedProfit=units.sum(),
                overlap=100*len(same)/len(events))
    return summary,delta,failed


def totals(x,broken):
    if len(x)!=len(broken):raise ValueError('alignment')
    if len(x)<10:return {}
    q=np.sort(x)
    row=dict(n=len(x),diff=q.sum(),positive=(q>1.e-10).sum(),negative=(q< -1.e-10).sum(),
        count=broken.sum(),zero=(np.abs(q)<=1.e-10).sum())
    # Drop whole tails only and do not release the identities, extrema or
    # per-issuer amounts. Interruption splits only for adequate groups.
    if len(q)>=40:
        row.update(lessPositive=q[:-10].sum(),lessNegative=q[10:].sum(),central=q[10:-10].sum())
    if min(broken.sum(),(~broken).sum())>=10:
        row.update(ordinary=x[~broken].sum(),interrupt=x[broken].sum())
    return row


def parts(db,b):
    t=b.trades
    # An old and a new order may come from different accounts, but the
    # underlying B and R2 admission days are disjoint.
    return [[q for q in t if bool(db.allowed[db.t[q.ix]])==yes]for yes in (True,False)]


def changes(db,old,new):
    assert (old.t0,old.last,old.nav[0])==(new.t0,new.last,new.nav[0])
    factor=100./old.nav[0]
    arms={}
    rows=[]
    for route,a,b in zip(('B','R2'),parts(db,old),parts(db,new),strict=True):
        if not len(a)+len(b):continue
        z,x,problem=match(a,b,factor)
        arms[route]=z
        rows.append((x,problem))
    amounts,flags=[np.concatenate(v) for v in zip(*rows)]
    exact=(new.nav[-1]-old.nav[-1])*factor
    error=abs(exact-amounts.sum())
    if error>1.e-6:raise ValueError('profit reconciliation')
    return arms,dict(error=error,**totals(amounts,flags))


def rule(db,src,arm,span,pause,minutes=0,amount=100,slots=10):
    k='stop1' if pause else 'base'
    state=After(db,src,k)
    sources=[state.source()]
    if arm is not None:sources.append(arm)
    r=simulate(db,sources,span,capital=amount*1.e6,participation=capacity(minutes),slots=slots)
    assert r.checks['unresolved']==0 and r.checks['maxSlots']<=slots
    assert not blocked(parts(db,r)[0],db.sid,k)
    r.banned=len(state.days)
    return r


def enough(src,limit,horizon):
    return replace(src,queue=[row if t+horizon<=limit else []for t,row in enumerate(src.queue)])


def four(db,src,arm,span,mins=0,amount=100,mature=False):
    if mature:
        src=enough(src,span[1],20)
        arm=enough(arm,span[1],10)
    return [rule(db,src,u,span,p,mins,amount)for u in (None,arm) for p in (False,True)]


def logs(records):
    # First decision close to T+1 close. First nav change must be zero.
    assert len(records)==4 and all(t.nav[0]==t.nav[1] for t in records)
    return np.column_stack([np.diff(np.log(t.nav[1:]))for t in records])


def levels(log,years):
    if len(log.shape)!=2 or log.shape[1]!=4 or len(log)==0 or years<=0:
        raise ValueError('period')
    return np.stack([v[0]for v in paths(log[None,:,:],years)])


def result(x):
    return x@MATRIX.T


def band(log,years,block,reps):
    if block<1 or reps<20 or block>len(log):raise ValueError('sampling')
    observed=result(levels(log,years))
    n=len(log)
    rng=np.random.default_rng(20261216+block+n)
    left=rng.integers(0,n,(reps,(n+block-1)//block))
    samples=[]
    for begin in range(0,reps,32):
        starts=left[begin:begin+32]
        idx=(starts[:,:,None]+np.arange(block)).reshape(len(starts),-1)[:,:n]%n
        samples.append(np.stack([result(y)for y in paths(log[idx],years)],axis=1))
    bank=np.concatenate(samples)
    sd=bank.std(axis=0,ddof=1)
    dev=np.abs(bank-observed)/np.where(sd>1.e-9,sd,np.inf)
    rad=sd*np.quantile(dev.max(axis=2),.95,axis=0)[:,None]
    lo,hi=np.percentile(bank,[2.5,97.5],axis=0)
    for i,k in enumerate(('cagr','draw')):
        for j,label in enumerate(EFFECTS):
            v=observed[i,j]
            w=rad[i,j]
            yield dict(metric=k,mode=label,block=block,reps=len(bank),pairs=3,diff=v,
                interval=[lo[i,j],hi[i,j]],simultaneous=[v-w,v+w])
