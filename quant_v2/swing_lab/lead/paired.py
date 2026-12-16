"""Cross-score a single set of out-of-year predictions under two exit definitions."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..pullback.walk import labels,annual
from ..pullback.outcomes import PRIMARY,play
from ..pullback.evidence import prior_quantile
from ..pullback.book import instructions,simulate,gap
from ..pullback.metrics import auc
from ..rebuild.validation import circular_sum
from ..rebuild.book import record
from .context import special
from .counter import FIXED,comparisons
from .explain import additions,costlier
from .industry import tags
from .learn import REPEAT
from .overlay import reserve
from .replica import calendar
from .signals import leadership,inverse,retests
from .statistics import event_summary,observed,family_bounds,samples

TRIALS=dict(main={},repeat=REPEAT,third={'seeds':(73313,30011),'shift':499391},
            fourth={'seeds':(193957,66221),'shift':89099})


def classify(db,tr,p):
    e=p.e
    x,seq=special(db,tr,p)
    ctx,up=additions(db,p)
    features=np.column_stack([x,ctx])
    out,y=labels(db,e,FIXED)
    core=p.masks['quiet']&up
    take={}
    prob={}
    for name,cfg in TRIALS.items():
        fit=annual(db,e,features,seq,y,out,FIXED,tag='fixed_'+name,years=range(2019,2027),**cfg)
        take[name]=prior_quantile(e.t,fit.raw['joint'][:,0],db.year[e.t],db)
        prob[name]=fit.prob['joint'][:,0].copy()
        np.testing.assert_array_equal(take[name],fit.raw['joint'][:,0]>=fit.limits[:,2])
        if name=='main':
            take['linear']=prior_quantile(e.t,fit.raw['linear'][:,0],db.year[e.t],db)
            prob['linear']=fit.prob['linear'][:,0].copy()
            take['frozen']=fit.frozen[:,0]>=fit.freeze_limits[2]
            prob['frozen']=fit.frozen[:,0].copy()
        del fit
    take['core']=np.ones(len(e),bool)
    take['rest']=~take['main']
    take['p55']=prob['main']>=.55
    return (core,{k:v[core] for k,v in take.items()},{k:v[core] for k,v in prob.items()})


def selection(db,e,out,sel,prob,span,reps=5000):
    ok,zz=observed(e,out,span)
    a,b=span
    i=ok&zz.fill
    yes=i&sel
    no=i&~sel
    if min(yes.sum(),no.sum())<3:
        return dict(n=yes.sum(),count=i.sum())
    # Compare *per fill*, then repeat per nomination counting unfilled at zero.
    allobs=ok&zz.mature
    j=allobs&sel
    k=allobs&~sel
    y=np.column_stack([np.where(zz.fill,zz.net,0.),zz.hit&zz.fill])
    x=np.zeros((b-a+1,12))
    for group,u in enumerate((yes,no,j,k)):
        np.add.at(x[:,group*3:group*3+3],e.t[u]-a,np.column_stack([np.ones(u.sum()),y[u]]))
    def diff(x):
        return 100*np.column_stack([x[:,j+1:j+3]/x[:,j:j+1]-x[:,j+4:j+6]/x[:,j+3:j+4]
                                    for j in (0,6)])
    obs=diff(x.sum(0,keepdims=True))[0]
    result=dict(n=yes.sum(),count=i.sum(),diff=obs,meanP=100*prob[yes].mean(),
                auc=auc(zz.hit[i],prob[i]),maxP=100*prob[i].max())
    for d in (20,60):
        m=circular_sum(x,d,reps,18833+a+d)
        valid=(m[:,::3]>0).all(1)
        if valid.sum()>.90*reps:
            result['ci'+str(d)]=np.percentile(diff(m[valid]),[2.5,97.5],axis=0)
    rng=np.random.default_rng(991493+a)
    v=np.zeros((reps,2))
    moved=0
    for yr in np.unique(db.year[e.t[i]]):
        group=i&(db.year[e.t]==yr)
        n=(group&yes).sum()
        if not n:
            continue
        if n<group.sum():
            moved+=n
        idx=np.argpartition(rng.random((reps,group.sum())),n-1,axis=1)[:,:n]
        v+=y[group][idx].sum(1)
    v*=100/yes.sum()
    result.update(bounds=np.percentile(v,[2.5,50,97.5],axis=0),movable=moved,reps=reps,
                  asGood=(v>=100*y[yes].mean(0)-1.e-9).sum(0))
    return result


def experiment(db,e,picks,probs,ranges):
    terms=dict(fixed=FIXED,peak=PRIMARY,short=replace(FIXED,stop=.03),
               delay=replace(FIXED,lag=2),wide=replace(FIXED,stop=.05))
    outputs={k:play(db,e,r) for k,r in terms.items()}
    stress={k:play(db,e,costlier(r)) for k,r in terms.items()}
    for pr,span in ranges.items():
        bank={}
        for mode,flag in picks.items():
            if mode=='frozen' and pr!='test':
                continue
            for case,rule in terms.items():
                if case in ('short','wide','delay') and mode not in ('main','core'):
                    continue
                out=outputs[case]
                hard=event_summary(e,stress[case],flag,span,rule.maturity,ci=False)
                z=event_summary(e,out,flag,span,rule.maturity)
                valid,ss=observed(e,out,span,rule.maturity)
                ov=valid & ss.fill & flag & picks['main']
                emit('ldCross',period=pr,mode=mode,case=case,overlap=ov.sum(),
                     stress=hard.get('ev'),**z)
                if case not in ('fixed','peak'):
                    continue
                if mode in probs:
                    emit('ldCrossDiff',period=pr,mode=mode,case=case,
                         **selection(db,e,out,flag,probs[mode],span))
                bank[mode+'_'+case]=samples(e,out,flag,span)[:,3:]
        for d in (20,60):
            family_bounds('cross_'+pr,bank,span,d)
    for yr in range(2020,2027):
        flag=picks['main']&(db.year[e.t]==yr)
        for case in ('fixed','peak'):
            emit('ldCrossYear',year=yr,case=case,
                 **event_summary(e,outputs[case],flag,ranges['since'],ci=False))


def ledgers(db,e,picks,rank,windows,top):
    for period,span in windows.items():
        if period=='early':
            continue
        for policy,plan in [('B',top),('low',low_atr(db,top))]:
            for case,rule in [('fixed',FIXED),('peak',PRIMARY),('hard',costlier(FIXED))]:
                out=play(db,e,rule)
                flag=instructions(db,e,picks['main'],rank)
                ref,_=simulate(db,span,plan,e,flag,'B',rule,out)
                for key in ('core','main'):
                    offers=instructions(db,e,picks[key],rank)
                    for mode in ('dip','last','seat'):
                        if mode=='dip' and policy=='low':
                            continue
                        if mode=='seat':
                            rr,z=reserve(db,span,plan,e,offers,rule,out)
                        else:
                            rr,z=simulate(db,span,plan,e,offers,mode,rule,out)
                        emit('ldCrossBook',period=period,base=policy,group=key,mode=mode,case=case,
                             **record(rr),pulls=z['pulls'],checked=z['checked'],**gap(rr,ref))


def study(db):
    tr=leadership(db)
    p=retests(db,tr,inverse(db))
    sector,flags=tags(db)
    top=prepare(db)
    core,picks,prob=classify(db,tr,p)
    np.testing.assert_array_equal(core,p.masks['quiet']&flags['peers'][1][p.e.ix])
    e=p.e.subset(core)
    windows=calendar(db)
    del windows['bridge']
    windows['since']=db.span(2020,2026)
    comparisons(db,tr,sector,top,e,{k:picks[k] for k in ('main','core')},windows)
    frames={k:windows[k] for k in ('since','pool','pre','test')}
    frames['early']=db.span(2020,2020)
    experiment(db,e,picks,prob,frames)
    ledgers(db,e,picks,p.rank[core],frames,top)
