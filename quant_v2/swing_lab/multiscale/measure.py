"""Prequential forecasts, paired calendar-block AUC and net order comparisons."""
import numpy as np
from ..evaluate import emit
from ..rebuild.validation import circular_sum
from ..pullback.metrics import auc
from ..pullback.evidence import projection
from ..pullback.inputs import same_day
from ..pullback.outcomes import play
from ..lead.statistics import observed,event_summary
from .walk import SPANS,TIME,LONG,HARD


def band(x,point):
    """Return simultaneous max-standardized-deviation and marginal envelopes."""
    sd=x.std(0,ddof=1)
    s=(np.abs(x-point)/np.where(sd>1.e-10,sd,np.inf)).reshape(len(x),-1)
    err=sd*np.quantile(s.max(1),.95)
    return np.stack((point-err,point+err)),np.percentile(x,[2.5,97.5],axis=0)


def compare(t,y,table,span,base,*,reps=3000):
    """Include each date with two classes once in within-date comparisons."""
    a,b=span
    tags=list(table)
    scores=np.column_stack([table[k] for k in tags])
    if not np.isfinite(scores).all() or len(t)!=len(y) or t.min()<a or t.max()>b:
        raise ValueError('prediction coverage')
    if y.sum()==0 or y.sum()==len(y):return []
    ref=tags.index(base)
    point,infl,match=[],[],[]
    for v in scores.T:
        A,I=projection(y,v)
        point.append(A)
        infl.append(I)
        match.append(same_day(t,y,v,span))
    valid=np.isfinite(match[0])
    assert np.all(np.isfinite(match)==valid)
    loss=(scores-y[:,None])**2
    terms=np.stack([point,loss.mean(0),np.asarray(match)[:,valid].mean(1)
                   if valid.any() else np.full(len(tags),np.nan)])
    m=len(tags)
    daily=np.zeros((b-a+1,2+3*m))
    np.add.at(daily[:,:1+2*m],t-a,np.column_stack((np.ones(len(t)),np.asarray(infl).T,loss)))
    daily[:,1+2*m:]=np.column_stack((valid,np.nan_to_num(np.asarray(match).T)))
    delta=terms-terms[:,ref:ref+1]
    outputs=[dict(mode=k,n=len(t),days=valid.sum(),metrics=terms[:,j],diff=delta[:,j],
                  expected=100*scores[:,j].mean(),actual=100*y.mean()) for j,k in enumerate(tags)]
    for d in (20,60):
        if b+1-a<d:continue
        sim=circular_sum(daily,d,reps,61105+a+d)
        sim=sim[sim[:,0]>0]
        arrays=[terms[0]+sim[:,1:1+m]/sim[:,:1],sim[:,1+m:1+2*m]/sim[:,:1]]
        if valid.sum()>=10:
            good=sim[:,1+2*m]>0
            if good.mean()>.95:
                arrays=[v[good] for v in arrays]
                arrays.append(sim[good,2+2*m:]/sim[good,1+2*m:2+2*m])
        for i,v in enumerate(arrays):
            dif=v-v[:,ref:ref+1]
            joint,single=band(dif,delta[i])
            for j,rec in enumerate(outputs):
                kk=('auc','brier','within')[i]+str(d)
                rec[kk]=[joint[:,j],single[:,j],np.percentile(v[:,j],[2.5,97.5])]
    return outputs


def exact_area(t,y,table,span,base,d,reps=3000,batch=72):
    """Direct weighted U statistic including half-credit ties. Resample all
    symbols of each day together, with a common draw across models.
    """
    a,b=span
    days=b+1-a
    if d>days:raise ValueError('short calendar')
    k,res=divmod(days,d)
    rng=np.random.default_rng(84220+d+a)
    tags=list(table)
    ref=tags.index(base)
    y=np.asarray(y,bool)
    specs=[]
    for v in table.values():
        pos=np.argsort(v,kind='stable')
        start=np.flatnonzero(np.r_[True,np.diff(v[pos])!=0])
        specs.append((t[pos]-a,y[pos],start))
    draws=[]
    for head in range(0,reps,batch):
        count=min(batch,reps-head)
        chunks=rng.integers(0,days,(count,k+(res>0)))
        times=(chunks[:,:,None]+np.arange(d)[None,None,:]).reshape(count,-1)[:,:days]%days
        weights=np.zeros((count,days))
        np.add.at(weights,(np.arange(count)[:,None],times),1.)
        row=[]
        for dt,s,part in specs:
            w=weights[:,dt]
            positive=np.add.reduceat(w*s,part,axis=1)
            negative=np.add.reduceat(w*(~s),part,axis=1)
            denom=positive.sum(1)*negative.sum(1)
            with np.errstate(invalid='ignore'):
                v=((negative.cumsum(1)-.5*negative)*positive).sum(1)/denom
            row.append(v)
        draws.append(np.column_stack(row))
    x=np.vstack(draws)
    x=x[np.isfinite(x).all(1)]
    point=np.array([auc(y,v) for v in table.values()])
    if len(x)<reps*.9:return []
    gap=point-point[ref]
    joint,marginal=band(x-x[:,ref:ref+1],gap)
    return [dict(mode=k,n=len(t),auc=point[j],diff=gap[j],interval=np.percentile(x[:,j],[2.5,97.5]),
                 joint=joint[:,j],marginal=marginal[:,j],draws=len(x)) for j,k in enumerate(tags)]


def simple_metrics(y,p):
    p=np.asarray(p)
    assert np.isfinite(p).all()
    return dict(n=len(p),actual=100*y.mean(),expected=100*p.mean(),auc=auc(y,p),
                brier=np.mean((p-y)**2),p55=(p>=.55).sum())


def assessment(db,e,out,forecasts,*,base='day',primary=(),groups=None,lag=10,
               yearly=True,direct=False,**meta):
    groups=groups if groups is not None else {'all':np.ones(len(e),bool)}
    for pr,years in SPANS.items():
        span=db.span(*years)
        inside,z=observed(e,out,span,lag)
        assert all(np.isfinite(v.p[inside]).all() for v in forecasts.values())
        for g,mask in groups.items():
            ix=inside&mask&z.fill
            t,y=e.t[ix],z.hit[ix]
            if len(y)<10:continue
            table={k:v.p[ix] for k,v in forecasts.items()}
            if g=='all':
                for r in compare(t,y,table,span,base):
                    mode=r['mode']
                    emit('mxPair',period=pr,group=g,control=base,**meta,**r,
                         raw=auc(y,forecasts[mode].raw[ix]))
            else:
                for k,v in table.items():
                    emit('mxSmall',period=pr,group=g,mode=k,**meta,**simple_metrics(y,v))
            if direct and len(y)>25 and primary:
                for d in (20,60):
                    for r in exact_area(t,y,{k:table[k] for k in primary},span,base,d):
                        emit('mxExact',period=pr,group=g,control=base,block=d,**meta,**r)
    if not yearly:return
    for yr in range(2020,2027):
        a,b=db.span(yr,yr)
        obs=(e.t>=a)&(e.t+lag<=b)&out.fill
        for k,v in forecasts.items():
            if obs.sum()>=10:
                emit('mxYear',year=yr,mode=k,**meta,**simple_metrics(out.hit[obs],v.p[obs]))


def stats(e,out,mask,span,lag=10,ci=True):
    r=event_summary(e,out,mask,span,lag,ci=False)
    if r['n']<10:return {k:r[k] for k in ('n','completed','signals')}
    if ci:r=event_summary(e,out,mask,span,lag)
    t=e.t
    use=mask&out.fill&(t>=span[0])&(t+lag<=span[1])
    v=100*out.net[use]
    assert len(v)==r['n']
    r.update(median=np.median(v),trim=[np.sort(v)[:-j].mean() for j in (1,3,5,10) if len(v)>j])
    return r


def choices(db,e,out,f,groups,*,extra=True,full=True,**meta):
    time,hard,long=(play(db,e,v) for v in (TIME,HARD,LONG))
    for p,years in SPANS.items():
        span=db.span(*years)
        inside,z=observed(e,out,span)
        for g,u in groups.items():
            for k,v in [('all',None),*f.items()]:
                opts={'eligible':u} if v is None else {'q90':u&v.pick,'p55':u&(v.p>=.55)}
                for how,mask in opts.items():
                    guide=stats(e,out,mask,span,ci=full and how!='p55')
                    if guide['n']>=10:
                        guide['stress']=stats(e,hard,mask,span,ci=False).get('ev')
                        if v is not None:
                            guide['expected']=100*v.p[mask&z.fill&inside].mean()
                    emit('mxEvent',period=p,mode=k,group=g,rule=how,**meta,**guide)
                    if extra and how!='p55':
                        for key,o,lag0 in [('time',time,10),('long',long,20)]:
                            emit('mxExit',period=p,mode=k,group=g,rule=key,**meta,
                                 **stats(e,o,mask,span,lag0,ci=False))


def offer_comparison(db,e,out,masks,base,*,lag=10,**meta):
    """Matched inference on per-signal return, realized hit and net per fill.
    Selection is decided without conditioning on any subsequent fill.
    """
    for p,years in SPANS.items():
        a,b=span=db.span(*years)
        inside,z=observed(e,out,span,lag)
        u=inside&z.mature
        bank={}
        for name,mask in masks.items():
            active=u&mask
            if (active&z.fill).sum()<10:continue
            q=np.zeros((b+1-a,4))
            np.add.at(q,e.t[active]-a,np.column_stack((np.ones(active.sum()),z.fill[active],
                         z.hit[active],np.nan_to_num(z.net[active]))))
            bank[name]=q
        if base not in bank or len(bank)<2:continue
        tags=list(bank)
        j=tags.index(base)
        obs=np.stack(list(bank.values()),axis=1)
        def estimate(w):
            return 100*np.stack((w[...,3]/w[...,0],w[...,2]/w[...,1],w[...,3]/w[...,1]),axis=-1)
        point=estimate(obs.sum(0))
        gap=point-point[j]
        for d in (20,60):
            sims=circular_sum(obs.reshape(len(obs),-1),d,3500,51009+a+d).reshape(3500,len(tags),4)
            sims=sims[(sims[:,:,1]>0).all(1)]
            if len(sims)<3150:continue
            y=estimate(sims)
            joint,single=band(y-y[:,j:j+1],gap)
            for i,k in enumerate(tags):
                emit('mxOffers',period=p,mode=k,control=base,block=d,**meta,point=point[i],delta=gap[i],
                     joint=joint[:,i],marginal=single[:,i],reps=len(y))
