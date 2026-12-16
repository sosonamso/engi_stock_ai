"""Mechanism diagnostics. Fixed boundary at signal close, separate later outcomes."""
from dataclasses import replace
import numpy as np

from ..data import C,O,H,L,VOL
from ..evaluate import emit
from ..pullback.walk import annual,labels
from ..pullback.evidence import prior_quantile
from ..pullback.outcomes import PRIMARY,play
from ..rebuild.validation import circular_sum
from .context import special
from .counter import FIXED
from .explain import costlier,additions
from .replica import calendar,omit
from .signals import leadership,inverse,retests
from .statistics import event_summary,observed,samples,family_bounds


def distance_masks(dist,take):
    far=dist>.08+1.e-10
    return dict(all=np.ones(len(take),bool),far=far,near=~far,ai=take,out=~take,
                farAI=far&take,nearAI=~far&take,farOut=far&~take,nearOut=~far&~take)


def payoff(e,x,y,selection,span):
    a,b=span
    yes=selection&(e.t>=a)&(e.t+10<=b)&x.fill&y.fill
    d=100*(y.net[yes]-x.net[yes])
    v=x.hit[yes]
    u=y.hit[yes]
    if len(d)<10:
        return dict(n=len(d))
    z=np.zeros((b-a+1,2))
    np.add.at(z,e.t[yes]-a,np.column_stack([np.ones(len(d)),d]))
    out=dict(n=len(d),same=np.isclose(d,0,atol=1.e-7).sum(),
             better=(d>1.e-7).sum(),worse=(d<-1.e-7).sum(),
             targetLost=(v&~u).sum(),targetGained=(u&~v).sum(),
             turned=((x.net[yes]>0)&(y.net[yes]<=0)).sum(),
             revived=((x.net[yes]<=0)&(y.net[yes]>0)).sum(),
             gained=d[d>0].sum()/len(d),lost=d[d<0].sum()/len(d),delta=d.mean())
    for k in (20,60):
        q=circular_sum(z,k,5000,81183+k+a)
        v=q[:,0]>0
        if v.mean()>.9:
            out['ci'+str(k)]=np.percentile(q[v,1]/q[v,0],[2.5,97.5])
    return out


def shuffle(db,e,x,select,dist,span,reps=5000):
    inside,res=observed(e,x,span)
    keep=inside&res.fill
    hi=select&keep
    if hi.sum()<5:
        return dict(n=hi.sum())
    groups=(db.year[e.t]*10+np.digitize(dist,[.08+1.e-10,.15+1.e-10])*2
            +(db.x[e.ix,32]>.045).astype(int))
    z=100*np.column_stack([x.net,x.hit])
    z=z[keep]
    chosen=hi[keep]
    strata=groups[keep]
    rng=np.random.default_rng(19041+span[0])
    sim=np.zeros((reps,2))
    movable=0
    for band in np.unique(strata):
        pool=np.flatnonzero(strata==band)
        n=chosen[pool].sum()
        if n==0:
            continue
        if n<len(pool):
            movable+=n
        idx=pool[np.argpartition(rng.random((reps,len(pool))),n-1,axis=1)[:,:n]]
        sim+=z[idx].sum(1)
    sim/=hi.sum()
    point=z[chosen].mean(0)
    return dict(n=hi.sum(),obs=point,mean=sim.mean(0),interval=np.percentile(sim,[2.5,97.5],axis=0),
                asGood=(sim>=point-1.e-8).sum(0),movable=movable,reps=reps)


def summary(db,e,sel,out,span,years=10):
    inside,z=observed(e,out,span,years)
    take=inside&z.fill&sel
    if take.sum()<10:
        return {}
    ret=100*z.net[take]
    extra=omit(ret,db.year[e.t[take]])
    return dict(median=np.median(ret),withoutYear=extra['left'],
                topRemoved=[np.sort(ret)[:-k].mean() for k in (1,3,5,10) if k<len(ret)],
                cap12=ret.clip(-12,12).mean(),neg=(ret<0).sum())


def character(db,p,tr,e,mask):
    origin_ix=np.flatnonzero(mask)
    assert len(origin_ix)==len(e)
    r=db.tape[db.lut[e.t,e.sid]]
    distance=e.peak/r[:,C]-1
    vol=db.tape[db.lut[e.t[:,None]+np.arange(-1,1),e.sid[:,None]],VOL].mean(1)
    prev=db.tape[db.lut[e.origin[:,None]+np.arange(-50,0),e.sid[:,None]],VOL].mean(1)
    demand=db.tape[db.lut[e.origin,e.sid],VOL]/db.tape[
        db.lut[e.origin[:,None]+np.arange(-20,0),e.sid[:,None]],VOL].mean(1)
    x=np.column_stack([distance*100,db.x[e.ix,32]*100,p.rank[origin_ix]*100,
                       tr.score[e.ix]*100,e.t-e.origin,100*(r[:,C]/p.pivot[origin_ix]-1),
                       demand,vol/prev,db.x[e.ix,2]*100,
                       100*(r[:,C]-r[:,L])/np.maximum(r[:,H]-r[:,L],1.e-9)])
    assert (x[:,6]>=1.5-1.e-8).all() and (x[:,7]<=.8+1.e-8).all()
    return distance,x


def study(db):
    tr=leadership(db)
    p=retests(db,tr,inverse(db))
    x,seq=special(db,tr,p)
    ctx,up=additions(db,p)
    out,y=labels(db,p.e,FIXED)
    fit=annual(db,p.e,np.column_stack([x,ctx]),seq,y,out,FIXED,tag='fixed_main',years=range(2019,2027))
    choice=prior_quantile(p.e.t,fit.raw['joint'][:,0],db.year[p.e.t],db)
    allp=p.masks['quiet']&up
    e=p.e.subset(allp)
    choice=choice[allp]
    dist,traits=character(db,p,tr,e,allp)
    groups=distance_masks(dist,choice)
    terms=dict(peak=PRIMARY,fixed=FIXED,peak3=replace(PRIMARY,stop=.03),short=replace(FIXED,stop=.03),
               delay=replace(PRIMARY,lag=2),hold10=replace(FIXED,gain=100.,stop=.99),
               hold20=replace(FIXED,gain=100.,stop=.99,days=20),
               thirty=replace(FIXED,gain=.30,days=20),
               potential=replace(FIXED,gain=.30,days=20,stop=.99))
    outputs={k:play(db,e,v) for k,v in terms.items()}
    hard={k:play(db,e,costlier(v)) for k,v in terms.items()}
    ranges=calendar(db)
    del ranges['bridge']
    ranges['since']=db.span(2020,2026)
    for pr,span in ranges.items():
        a,b=span
        bank={}
        valid=observed(e,outputs['fixed'],span)
        for name,sel in groups.items():
            if pr in ('full','vintage') and name not in ('all','far','near'):
                continue
            if pr in ('full','since','pool','test') and name in ('all','ai','far','near','out'):
                take=sel&valid[0]&valid[1].fill
                for label,m in [('every',take),('hit',take&outputs['fixed'].hit),
                                ('miss',take&~outputs['fixed'].hit)]:
                    if m.sum()>=10:
                        emit('ldTraits',period=pr,mode=name,group=label,n=m.sum(),avg=traits[m].mean(0),
                             percentiles=np.percentile(traits[m],[25,50,75],axis=0))
            for case,rule in terms.items():
                if case not in ('fixed','peak') and name not in ('all','far','near','ai'):
                    continue
                z=event_summary(e,outputs[case],sel,span,rule.maturity)
                if z['n']<10:
                    z={k:z[k] for k in ('signals','completed','n')}
                else:
                    z['stress']=event_summary(e,hard[case],sel,span,rule.maturity,ci=False)['ev']
                    z.update(summary(db,e,sel,outputs[case],span,rule.maturity))
                emit('ldScope',period=pr,mode=name,case=case,**z)
                if case in ('peak','fixed'):
                    bank[name+'_'+case]=samples(e,outputs[case],sel,span)[:,3:]
            for u,v in [('fixed','peak'),('fixed','short'),('peak','peak3')]:
                emit('ldPay',period=pr,mode=name,base=u,case=v,
                     **payoff(e,outputs[u],outputs[v],sel,span))
            if name in ('ai','all','far','near'):
                keep=(e.t>=a)&(e.t+20<=b)&sel&outputs['thirty'].fill
                x=outputs['thirty'].hit[keep]
                z=outputs['potential'].hit[keep]
                assert (x<=z).all()
                emit('ldThirty',period=pr,mode=name,n=len(x),success=x.sum(),potential=z.sum(),
                     lost=(~x&z).sum(),ties=outputs['thirty'].tie[keep].sum())
        for d in (20,60):
            family_bounds('scope_'+pr,bank,span,d)
        if pr not in ('full','vintage'):
            for case in ('fixed','peak'):
                emit('ldConditional',period=pr,case=case,**shuffle(db,e,outputs[case],choice,dist,span))
