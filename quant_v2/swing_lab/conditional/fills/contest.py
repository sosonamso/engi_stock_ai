"""Frozen challenger against three existing entries. No production writes."""
from dataclasses import replace
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..statistics import period
from .execution import plan,recovery_arms
from .unscored import EPOCH
from .deployment import restart_days,outcomes,summary
from .inception import sample
from .contest_books import (modes,account,account_stats,prepared,limits,fresh,
                            ORDER,WATCH,MATCH,WINDOWS)

REPS=4000
REF=('standard','touch','liquidOpen')
WIDTH=(252,756)


def paths(log,years):
    """Compound each sample. A decline on the first day must count."""
    u=np.cumsum(log,axis=1)
    low=np.min(u-np.maximum(0.,np.maximum.accumulate(u,axis=1)),axis=1)
    return 100*np.expm1(u[:,-1]/years),100*np.expm1(low)


def bands(x,names,pairs,years,block,reps):
    """Paired circular paths, max-t ranges per metric across comparisons."""
    n=len(x)
    assert block>0 and n>=block and reps>1 and len(x.shape)==2
    rng=np.random.default_rng(20261216+block+n)
    vs=np.array([(names.index(i),names.index(j)) for i,j in pairs])
    def changes(y):return y[:,vs[:,0]]-y[:,vs[:,1]]
    point=paths(x[None,:,:],years)
    start=rng.integers(0,n,(reps,(n+block-1)//block))
    bank=[[],[]]
    for i in range(0,reps,32):
        ids=(start[i:i+32,:,None]+np.arange(block)).reshape(len(start[i:i+32]),-1)[:,:n]%n
        for a,v in zip(bank,paths(x[ids],years)):a.append(changes(v))
    for metric,base,chunks in zip(('cagr','draw'),point,bank):
        observed=changes(base)[0]
        dist=np.concatenate(chunks)
        sd=dist.std(0,ddof=1)
        maxdev=(np.abs(dist-observed)/np.where(sd>1.e-9,sd,np.inf)).max(1)
        margin=np.quantile(maxdev,.95)*sd
        for k,(i,j) in enumerate(pairs):
            value=observed[k]
            yield metric,dict(mode=i,control=j,diff=value,reps=reps,pairs=len(pairs),
                    simultaneous=[value-margin[k],value+margin[k]],
                    interval=np.percentile(dist[:,k],[2.5,97.5]))


def compare(db,spec,arm,tag,p,span):
    meta=dict(group=tag,period=p,entry='B',overlay='combo')
    records={}
    for k in ORDER:
        r=account(db,spec,arm,k,span)
        v=account_stats(db,r,spec,k,tag=='regular' and p=='all')
        emit('rsFinalBook',**meta,mode=k,**v)
        if len(r.trades)>=10:records[k]=r
    names=list(records)
    pairs=[(a,b) for a,b in MATCH if a in names and b in names]
    if not pairs:return
    x=np.column_stack([np.log1p(r.series()) for r in records.values()])
    for b in (20,60) if p=='all' else (60,):
        for metric,z in bands(x,names,pairs,records[names[0]].length,b,REPS):
            emit('rsFinalCI' if metric=='cagr' else 'rsFinalDD',block=b,**meta,**z)
    if len(records)==len(ORDER):
        for field in ('cagr','dd','total','tail','exposure','win','avg'):
            a=np.array([records[k].metrics()[field] for k in ORDER[2:]]).reshape(2,2,2)
            for j,factor in enumerate(('volume','zone','pause')):
                v=np.diff(a,axis=j).ravel()
                emit('rsFinalEffect',**meta,metric=field,factor=factor,mean=v.mean(),
                    low=v.min(),high=v.max(),positive=(v>0).sum())


def stress(db,spec,full,arm,tag,p,span):
    tests=[('matched','equal',100),('auction','auction',100),('reverse','reverse',100),
           ('full','default',100),('mature','default',100)]
    tests.extend(('size','default',size) for size in (10,30,300))
    for case,volume,size in tests:
        use=full if case=='full' else spec
        for k in ORDER if p=='all' else WATCH:
            q=account(db,use,arm,k,span,volume,capital=size*1.e6,mature=case=='mature')
            stat=account_stats(db,q,use,k)
            keys='n offered total cagr dd exposure worstday win avg tail gain loss end blocked open expiry maxSlots minCash'
            emit('rsFinalStress',group=tag,period=p,case=case,size=size,mode=k,
                 **{w:stat[w] for w in keys.split() if w in stat})


def validate(db,spec,arm,key,volume,book,first,last,amount=1.e8):
    raw=account(db,spec,arm,key,(first,last),volume,capital=amount)
    u,num=fresh(book,first,last,amount)
    assert num==raw.rejected
    # On a shorter window, the primary book closes everything on its
    # final date. The ticket engine marks through that close instead.
    end=len(u)-int(last<len(book))
    np.testing.assert_allclose(u[:end],raw.nav[:end],rtol=1.e-10,atol=.01)
    return float(np.abs(u[:end]-raw.nav[:end]).max())


def rolling(db,spec,arm,tag,span):
    first,last=span
    months=restart_days(db,first,last)
    sel={w:sample(first,last,w,months) for w in WIDTH}
    starts=set()
    for w,d in sel.items():
        del d['daily']
        for dates in d.values():starts.update(dates)
    stats={}
    for key in WATCH:
        parts=prepared(db,spec,arm,key,span)
        for volume in WINDOWS:
            book=limits(parts,volume)
            sample_start=months[len(months)//3]
            checks=[validate(db,spec,arm,key,volume,book,first,last),
                validate(db,spec,arm,key,volume,book,sample_start,last),
                validate(db,spec,arm,key,volume,book,sample_start,sample_start+252,3.e7)]
            emit('rsFinalAudit',group=tag,mode=key,volume=volume,verified=len(checks),error=max(checks))
            for t in sorted(starts):
                nav,_=fresh(book,t,min(t+max(WIDTH),last))
                for w in WIDTH:
                    if t+w<=last:stats[volume,key,t,w]=outcomes(nav,w)
    for volume in WINDOWS:
        for w in WIDTH:
            for step,dates in sel[w].items():
                if not len(dates):continue
                cells={k:np.array([stats[volume,k,t,w] for t in dates]) for k in WATCH}
                for k,j in [('zoneWait',q) for q in REF]+[('unionWait','zoneWait'),('liquidOpen','standard')]:
                    extra={}
                    if step!='month':
                        extra=dict(starts=[db.dates[t] for t in dates],ends=[db.dates[t+w] for t in dates],
                                   levels=cells[k],base=cells[j])
                    emit('rsFinalRoll',group=tag,mode=k,control=j,width=w,step=step,volume=volume,
                         **extra,**summary(cells[k],cells[j]))


def study(db):
    top=prepare(db)
    spans={p:period(db,w) for p,w in EPOCH.items()}
    for tag,base in recovery_arms(db).items():
        arm=replace(base,daily=2)
        a=plan(db,top,tag)
        spec=modes(a)
        full=modes(a,True)
        for p,span in spans.items():
            compare(db,spec,arm,tag,p,span)
            if p in ('all','recent','pre','y26'):stress(db,spec,full,arm,tag,p,span)
        rolling(db,spec,arm,tag,spans['all'])
