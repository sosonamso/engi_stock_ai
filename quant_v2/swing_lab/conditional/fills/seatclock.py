"""Test whether the prior B release schedule is informative outside B."""
from copy import copy
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ...shortlist import prepare
from ...rebuild.book import TESTS
from ...rebuild.validation import circular_sum
from ..statistics import period
from ..ledger import simulate
from .execution import plan,recovery_arms
from .hold_trials import tables
from .marketedge import ERAS
from .missing import evaluate_all
from .seat_account import cells,context
from .contest import bands
from .release_lots import MODES,After,classify,blocked

REPS=4000
RANGES=('all','main','hist','pre','recent','y26')
MAIN=('submitted','free','clock')
BASKET=('B','second','rest','gap')


def source(db,top,span,v):
    a,b=span
    cut=copy(db)
    cut.days=b+1
    n=b-a-HOLD+1
    y=np.zeros((n,4))
    for m,t in enumerate(range(a,b+1-HOLD)):
        if not v.active[m]:continue
        sl=db.sl(t)
        idx=np.lexsort((-db.x[sl,44],-db.base[sl]))
        assert np.array_equal(np.array(top[t]),idx[:10]+sl.start)
        _,profit,_=evaluate_all(cut,t,TESTS['strict'])
        p=profit[idx]*100
        y[m,:3]=p[:10].mean(),p[10:20].mean(),p[10:].mean()
        y[m,3]=y[m,0]-y[m,2]
    err=np.max(abs(y[:,0]-v.full[:n]))
    assert err<1.e-5
    return y,err


def estimates(y,w,parts,block):
    use=np.column_stack([w[k] for k in parts])
    dim=y.shape[1]
    m=use.shape[1]
    full=np.column_stack([use,(use[:,:,None]*y[:,None]).reshape(len(y),-1)])
    a=circular_sum(full,block,REPS,634+block+len(full))
    a=a[a[:,:m].min(axis=1)>0.]
    def summary(rows):
        values=rows[:,m:].reshape(len(rows),m,dim)/rows[:,:m,None]
        return values[:,1:]-values[:,:1]
    if len(a)<.9*REPS:return
    center=summary(full.sum(axis=0,keepdims=True))[0]
    sample=summary(a)
    sd=sample.std(axis=0,ddof=1)
    u=np.abs(sample-center)/np.where(sd>1.e-9,sd,np.inf)
    crit=np.quantile(u.max(axis=(1,2)),.95)
    low,high=np.percentile(sample,[2.5,97.5],axis=0)
    for i,k in enumerate(parts[1:]):
        for j,b in enumerate(BASKET):
            x=center[i,j]
            radius=crit*sd[i,j]
            yield dict(mode=k,basket=b,diff=x,interval=[low[i,j],high[i,j]],
                simultaneous=[x-radius,x+radius],pairs=(m-1)*dim,reps=len(a),block=block)


def study_dates(db,top,s,no,p,span):
    z=cells(db,s,no,span)
    v=context(z)
    y,err=source(db,top,span,v)
    n=len(y)
    c=classify(v.active[:n],v.count[:n],v.open[:n],z.ledger.trades,span[0])
    for strip in (0,20):
        if strip and p not in ('all','main','pre'):continue
        w={k:a[strip:] for k,a in c.items()}
        response=y[strip:]
        for k,a in w.items():
            ok=a>0
            u={}
            if ok.sum()>=10:
                u.update(ev=np.average(response,axis=0,weights=a),effective=a.sum()**2/np.square(a).sum())
            emit('rsReleaseDates',period=p,strip=strip,mode=k,days=ok.sum(),total=a.sum(),
                 audit=err,**u)
        for block in ((20,60,120) if p=='all' and not strip else (60,)):
            for values in estimates(response,w,('equal',*MAIN),block):
                emit('rsReleaseMean',period=p,strip=strip,**values)
    return z.ledger


def policy(db,s,a,span,p,g,r,check):
    levels={}
    for k in MODES:
        guard=After(db,s,k)
        z=simulate(db,[guard.source(),a],span)
        assert z.checks['unresolved']==0
        m=z.metrics()
        fields='n cagr dd avg exposure win total sharpe break end'.split()
        actual=[q for q in z.trades if db.allowed[db.t[q.ix]]]
        assert not blocked(actual,db.sid,k)
        if k=='base':
            control=actual
            reference=m['total']
            if check is not None:np.testing.assert_allclose(z.nav,check.nav,atol=.01,rtol=1.e-10)
        prior=blocked(control,db.sid,k)
        effect={}
        if len(prior)>=10:
            cash=sum(q.proceeds-q.cost for q in prior)/1.e6
            effect=dict(priorAvg=100*np.mean([q.pnl for q in prior]),priorTotal=cash,
                changed=m['total']-reference+cash,priorWin=100*np.mean([q.pnl>0 for q in prior]))
        emit('rsReleaseBook',mode=k,period=p,group=g,route=r,**{k:m[k]for k in fields},
            original=len(prior),days=len(guard.days),submitted=z.offered,nB=len(actual),nR=m['n']-len(actual),**effect)
        levels[k]=z.series()[1:]
    log=np.log1p(np.column_stack(list(levels.values())))
    for metric,row in bands(log,list(levels),[(k,'base')for k in levels if k!='base'],z.length,60,REPS):
        emit('rsReleaseCI',period=p,group=g,route=r,metric=metric,**row)


def study(db):
    top=prepare(db)
    for g,arm in recovery_arms(db).items():
        s=tables(plan(db,top,g))['B']
        arm=replace(arm,daily=2)
        no=replace(arm,queue=[[] for _ in arm.queue])
        for p in RANGES:
            span=period(db,ERAS[p])
            check=study_dates(db,top,s,no,p,span) if g=='regular' else None
            policy(db,s,no,span,p,g,'solo',check)
            policy(db,s,arm,span,p,g,'combo',None)
