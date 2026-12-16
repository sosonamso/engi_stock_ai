"""Placebo controls for the apparent tail of crossing probabilities."""
from dataclasses import replace
import numpy as np
from ..data import HOLD
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.validation import circular_sum
from .bplace import flatix,stop
from .router import design
from .prediction import historybits,predict
from .observations import extra
from .opportunity import labels
from .ledger import original,compare,simulate
from .statistics import period


def peers(db,top,select,n=5):
    ix=np.flatnonzero(select)
    b=extra(db)[db.lut[db.t,db.sid],1]
    scale=np.array([.03,.10,.02,1.])
    out=np.zeros((len(ix),n),int)
    for j,k in enumerate(ix):
        t=db.t[k]
        sl=db.sl(t)
        raw=np.arange(sl.start,sl.stop)
        ids=raw[(b[raw]==b[k])&~np.isin(raw,top[t])]
        if len(ids)<n:raise ValueError('thin board')
        risk=np.array([0,2,32,44])
        d=((db.x[ids[:,None],risk]-db.x[k,risk])/scale)**2
        out[j]=ids[np.argsort(d.sum(axis=1),kind='stable')[:n]]
    return out


def binmean(days,values,mask,n):
    count=np.bincount(days[mask],minlength=n)
    total=np.bincount(days[mask],weights=values[mask],minlength=n)
    return np.divide(total,count,out=np.full(n,np.nan),where=count>0)


def calendar(db,tag,mode,t,gain,flag,near):
    dg=gain*100
    selected=binmean(t,dg,flag,db.days)
    rest=binmean(t,dg,~flag,db.days)
    pool=binmean(t,dg,np.ones_like(flag),db.days)
    outside=binmean(t[flag],near*100,np.ones(flag.sum(),bool),db.days)
    for p in ('since','prior','test','middle','before26','recent25'):
        a,b=period(db,p)
        i=np.arange(a,b+1)
        active=np.isfinite(selected[i])&(i+HOLD<=b)
        other=active&np.isfinite(rest[i])
        n=int(active.sum())
        if n<10:continue
        unmarked=np.isfinite(pool[i])&~active&(i+HOLD<=b)
        metrics=dict(period=p,mode=mode,group=tag,days=n,otherDays=other.sum(),
            absent=unmarked.sum(),selected=selected[i[active]].mean(),
            pool=pool[i[active]].mean(),ordinary=pool[i[unmarked]].mean(),
            outside=outside[i[active]].mean())
        mat=np.column_stack([active,other,unmarked,np.where(active,selected[i]-outside[i],0.),
             np.where(other,selected[i]-rest[i],0.),np.where(active,pool[i],0.),np.where(unmarked,pool[i],0.)])
        hist=circular_sum(mat,60,4000,len(i)+754)
        for name,x,k in [('basket',3,0),('remaining',4,1),('timing',5,0)]:
            valid=hist[:,k]>0
            if name=='timing':valid&=hist[:,2]>0
            if valid.mean()<.9 or mat[:,k].sum()<10:continue
            def diff(v):
                test=v[...,x]/v[...,k]
                if name=='timing':test-=v[...,6]/v[...,2]
                return test
            metrics[name]=diff(mat.sum(0))
            metrics[name+'CI']=np.percentile(diff(hist[valid]),[2.5,97.5])
        emit('rsPeers',**metrics)


def seats(src,flag,all_names=False):
    return replace(src,queue=[([i for i in row if all_names or flag[i]]
                  if any(flag[i] for i in row) else []) for row in src.queue])


def shuffle(db,src,flag,tag,reps=200):
    rng=np.random.default_rng(71994)
    sizes=[(t,q,sum(flag[q])) for t,q in enumerate(src.queue) if q and any(flag[q])]
    names=seats(src,flag)
    windows=('since','test','middle')
    spans=[period(db,p) for p in windows]
    def report(book):
        m=[simulate(db,[book],span).metrics() for span in spans]
        return [[q[k] for k in ('n','cagr','dd','exposure','avg')] for q in m]
    scores=[]
    for _ in range(reps):
        queue=[[] for t in range(db.days)]
        for t,q,n in sizes:
            ids=np.sort(rng.choice(len(q),size=n,replace=False))
            queue[t]=[q[i] for i in ids]
        scores.append(report(replace(src,queue=queue)))
    actual=report(names)
    for j,p in enumerate(windows):
        z=np.asarray(scores)[:,j]
        emit('rsShuffle',group=tag,period=p,n=reps,actual=actual[j],
             levels=np.percentile(z,[5,50,95],axis=0),share=(z[:,1]>=actual[j][1]).mean()*100)


def study(db):
    top=prepare(db)
    rows=low_atr(db,top)
    ix=flatix(rows)
    s=stop(db,ix)
    op=original(db,rows)
    y=labels(db,s,ix)
    z=labels(db,op,ix)
    x=design(db,ix,rows)
    for tag,u in [('rich',np.column_stack([x['full'],historybits(db,ix)])),('simple',x['simple'])]:
        flag=predict(db,y,u)['prob']>=.65
        mask=np.zeros(db.n,bool)
        mask[ix[flag]]=True
        assert np.array_equal(np.sort(ix[flag]),np.flatnonzero(mask))
        cases=peers(db,top,mask)
        # Restore the original B rank order for date aggregation.
        keys=cases[np.searchsorted(np.flatnonzero(mask),ix[flag])].ravel()
        assert np.array_equal(db.t[keys],np.repeat(y.t[flag],5))
        for mode,out,book in [('one',y,stop(db,keys)),('open',z,op)]:
            controls=labels(db,book,keys).gain.reshape(-1,5).mean(1)
            calendar(db,tag,mode,y.t,out.gain,flag,controls)
        auction=replace(s,auction=np.ones(len(ix),bool))
        book={'one': [seats(s,flag)],'open':[seats(auction,flag)],
              'openAll':[seats(auction,flag,True)],'oneAll':[seats(s,flag,True)]}
        compare(db,book,('since','test','middle','prior','before26'),'timing',group=tag,control='one')
        shuffle(db,s,flag,tag)
