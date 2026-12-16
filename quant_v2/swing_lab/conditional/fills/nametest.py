"""Date-matched 10-stock tests, each with independent opportunity and cash results."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ...shortlist import prepare
from ...rebuild.validation import circular_sum
from ...rebuild.book import TESTS
from ..statistics import period
from .name_match import rotations
from .missing import evaluate_all
from .execution import plan,recovery_arms
from .contest import bands
from .contest_books import account,modes
from .marketedge import ERAS

REPS=4000
CLOCK=('all','pre','main','hist','recent','y26')
ROUTES={'solo':'standard','combo':'standard','zone':'zoneWait'}
INFO=('n','offered','win','avg','gain','loss','cagr','dd','total','sharpe','worstday','exposure','end','break')


def checks(db,c,p,span):
    a,b=span
    n=sum(len(row) for row in c.queues['B'][a:b])
    if n<10:raise ValueError('interval')
    for name in c.queues:
        u=c.balance[name][a:b].sum(axis=0)
        x=c.used[name][a:b].sum()
        same,stay=c.counts[a:b].sum(axis=0)
        emit('rsNameBalance',period=p,mode=name,offers=n,board=u[0],coverage=u[1],industry=u[2],
             deviation=100*u[3:]/n,repeat=x,tracked=same,kept=stay)


def spread(s,entries,width,reps):
    n,m=s.shape
    proto=np.column_stack([s,entries])
    point=s.sum(axis=0)/entries.sum()
    v=circular_sum(proto,width,reps,6258+width+n)
    v=v[v[:,-1]>0]
    draws=v[:,:m]/v[:,m:]
    raw=point[0]-point[1:]
    cross=draws[:,:1]-draws[:,1:]
    sd=cross.std(axis=0,ddof=1)
    z=np.abs(cross-raw)/np.where(sd>1.e-10,sd,np.inf)
    cut=np.quantile(z.max(axis=1),.95)
    for i,y in enumerate(raw):
        yield dict(estimate=y,raw=np.percentile(cross[:,i],[2.5,97.5]),
                   simultaneous=[y-cut*sd[i],y+cut*sd[i]],reps=len(v),block=width,pairs=len(raw))


def daily(db,c,tag,periods):
    names=[*c.queues,'rest']
    n=len(names)
    terms=TESTS['strict' if tag=='regular' else 'capped']
    values=np.zeros((db.days,n,4))
    available=np.zeros(db.days)
    delayed={}
    for t in range(db.days-HOLD):
        if not len(c.queues['B'][t]):continue
        fill,gain,x=evaluate_all(db,t,terms)
        start=db.sl(t).start
        available[t]=1
        def data(f,v):
            rows=[]
            for k in names:
                if k=='rest':
                    ix=np.ones(len(v),bool)
                    ix[np.array(c.queues['B'][t])-start]=False
                else:ix=np.array(c.queues[k][t])-start
                y=v[ix]
                rows.append([len(y),f[ix].sum(),(y>0).sum(),100*y.mean()])
            return rows
        values[t]=data(fill,gain)
        if x.any():
            from copy import copy
            for a,b in set(periods.values()):
                if a<=t and t+HOLD<=b<db.days-1:
                    cutoff=copy(db)
                    cutoff.days=b+1
                    f,v,_=evaluate_all(cutoff,t,terms)
                    delayed[t,b]=data(f,v)
    for p,span in periods.items():
        a,b=span
        # Only original decision dates with a complete 20-session allocation.
        # Reconcile 20th-day locks to the terminal policy of each subperiod.
        end=b+1-HOLD
        x=values[a:end].copy()
        for (t,last),vals in delayed.items():
            if last==b and a<=t<end:x[t-a]=vals
        days=available[a:end]
        if days.sum()<1:continue
        for j,k in enumerate(names):
            num,fills,won,rate=x[:,j].sum(axis=0)
            emit('rsNameDaily',group=tag,period=p,mode=k,dates=days.sum(),n=num,fills=fills,win=100*won/fills if fills else None,
                ev=rate/days.sum(),wins=won,withExt=True)
        for width in ([20,60,120] if p=='all' and tag=='regular' else [60]):
            for k,m in zip(names[1:],spread(x[:,:,3],days,width,REPS)):
                emit('rsNameDiff',group=tag,period=p,mode='B',control=k,**m)


def run(db,c,tag,arm,periods):
    skip=replace(arm,queue=[[] for _ in arm.queue])
    weights=None
    cross={}
    for k,rows in c.queues.items():
        opts=plan(db,rows,tag)
        if weights is None:
            assert k=='B'
            weights=opts.weights
        for mode in (('own','fixed') if k!='B' and tag=='regular' else ('own',)):
            if mode=='fixed':opts=SimpleNamespace(**{**vars(opts),'weights':weights})
            spec=modes(opts)
            for p,span in periods.items():
                if mode=='fixed' and p not in ('all','main'):continue
                for label,route in ROUTES.items():
                    if mode=='fixed' and label!='solo':continue
                    result=account(db,spec,skip if label=='solo' else arm,route,span)
                    z=result.metrics()
                    emit('rsNameBook',group=tag,period=p,mode=k,size=mode,route=label,
                        **{field:z[field] for field in INFO},expiry=result.rejected,
                        r2=sum(not db.allowed[db.t[u.ix]] for u in result.trades))
                    if mode=='own':cross.setdefault((p,label),{})[k]=result
    for (p,label),books in cross.items():
        names=list(books)
        assert names[0]=='B'
        x=np.column_stack([np.diff(np.log(r.nav)) for r in books.values()])
        pairs=[('B',k) for k in names[1:]]
        for metric,q in bands(x,names,pairs,books['B'].length,60,REPS):
            emit('rsNameCI',group=tag,period=p,route=label,metric=metric,**q)


def study(db):
    top=prepare(db)
    c=rotations(db,top)
    periods={p:period(db,ERAS[p]) for p in CLOCK}
    for p,span in periods.items():checks(db,c,p,span)
    for tag,raw in recovery_arms(db).items():
        sub=periods if tag=='regular' else {p:periods[p] for p in ('all','pre','main','recent')}
        daily(db,c,tag,sub)
        run(db,c,tag,replace(raw,daily=2),sub)
