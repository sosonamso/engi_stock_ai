"""Stress the observed EPS crossover, B reorder and large-target effects."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.book import Strategy,TESTS,replay,record
from ..rebuild.settlement import reconcile
from ..rebuild.validation import circular_sum
from ..pullback.book import instructions,simulate,gap
from ..pullback.evidence import prior_quantile
from ..pullback.outcomes import PRIMARY,play
from ..pullback.walk import annual,labels
from ..joint.accounts import effects
from .replica import calendar,omit
from .earnings import indicators,arrange,formal
from .releases import ordinal,WIDTH
from .signals import leadership,inverse,retests
from .context import special
from .counter import FIXED
from .explain import costlier,additions
from .overlay import reserve,calendar_stress
from .statistics import event_summary,observed,samples
from .risk import details
from .distance import summary


def switches(x,days):
    f=indicators(x[:,0],days)
    back=f['back']
    return dict(**f,late=indicators(x[:,1],days)['back'],neg=back&(x[:,0,6]<0),
                quarter=back&~f['annual'],operating=back&(x[:,0,8]>0),
                consolidated=back&(x[:,0,2]>0),steady=f['known']&~back)


def permutation(v,take,strata,n=6000):
    """Conditional randomization. Only observed labels enter the comparison."""
    if take.sum()<10:
        return {}
    draws=np.zeros((n,v.shape[1]))
    rng=np.random.default_rng(702015+len(v))
    free=0
    for k in np.unique(strata):
        idx=np.flatnonzero(strata==k)
        m=take[idx].sum()
        if not m:
            continue
        if m<len(idx):
            free+=m
        ids=idx[np.argpartition(rng.random((n,len(idx))),m-1,axis=1)[:,:m]]
        draws+=v[ids].sum(1)
    draws/=take.sum()
    obs=v[take].mean(0)
    return dict(n=take.sum(),pool=len(v),movable=free,reps=n,obs=obs,
                bounds=np.percentile(draws,[2.5,50,97.5],axis=0),asGood=(draws>=obs-1.e-8).sum(0))


def bands(bank,case,span):
    """Broader uncertainty for small subgroups. Include both hits and EV."""
    names=list(bank)
    raw=np.stack(list(bank.values()),axis=-1)
    n=raw.sum(0)
    keep=(n[0]>=10)&((raw[:,0]>0).sum(0)>=8)
    for d in (20,60):
        draw=circular_sum(raw.reshape(len(raw),-1),d,5000,88071+d+span[0]).reshape(5000,3,-1)
        ok=keep&((draw[:,0]>0).mean(0)>=.985)
        if not ok.any():
            continue
        valid=(draw[:,0,ok]>0).all(1)
        if valid.sum()<3500:
            continue
        obs=100*n[1:,ok]/n[0,ok]
        sims=100*draw[valid][:,1:,ok]/draw[valid][:,:1,ok]
        sd=sims.std(0,ddof=1)
        crit=np.quantile((abs(sims-obs)/np.maximum(sd,1.e-9)).max((1,2)),.95)
        for i,key in enumerate(np.array(names)[ok]):
            if key.endswith('_back'):
                emit('ldSwitchBand',period='pool',case=case,mode=str(key),block=d,
                     estimates=int(2*ok.sum()),point=obs[:,i],lo=obs[:,i]-crit*sd[:,i],
                     hi=obs[:,i]+crit*sd[:,i],reps=valid.sum())


def turnover(db,quiet,up,sector,table,dates,span):
    e=quiet
    data=table[e.ix]
    f=switches(data,dates[e.t])
    selectors={g+'_'+j:want&f[j] for g,want in
        [('all',np.ones(len(e),bool)),('core',up),('other',~up)]
        for j in ('known','steady','back','late','neg','quarter','operating','consolidated')}
    selectors.update(extended=up|f['back'],increment=f['back']&~up)
    for mode,rule in [('fixed',FIXED),('peak',PRIMARY),('wait',replace(FIXED,lag=2))]:
        out=play(db,e,rule)
        hard=play(db,e,costlier(rule))
        for pr in (('pool',) if mode=='wait' else ('test','pre','pool')):
            a,b=span[pr]
            inside,seen=observed(e,out,(a,b),rule.maturity)
            for key,take in selectors.items():
                if pr!='pool' and key not in ('all_back','core_back','other_back','extended','all_steady'):
                    continue
                obs=event_summary(e,out,take,(a,b),rule.maturity)
                if obs['n']<10:
                    obs={k:obs[k] for k in ('signals','completed','n')}
                else:
                    obs['stress']=event_summary(e,hard,take,(a,b),rule.maturity,ci=False)['ev']
                    idx=take&inside&seen.fill
                    obs.update(summary(db,e,take,out,(a,b),rule.maturity))
                    obs.update(symbols=len(np.unique(e.sid[idx])),
                               years=len(np.unique(db.year[e.t[idx]])))
                    if key.startswith('core'):
                        obs['industry']=omit(out.net[idx]*100,sector[e.ix[idx]])
                emit('ldSwitch',period=pr,case=mode,mode=key,**obs)
            if pr!='pool' or mode=='wait':
                continue
            bank={}
            masks=formal(data[:,0],dates[e.t])
            masks.update({k:f[k] for k in ('back','neg','operating','consolidated')
                          if k in f})
            masks['quarterBack']=f['quarter']
            for group,want in [('all',np.ones(len(e),bool)),('core',up),('other',~up)]:
                for k,take in masks.items():
                    bank[group+'_'+k]=samples(e,out,take&want,(a,b))[:,3:]
                u=inside&seen.fill&want&f['known']
                metrics=100*np.column_stack([out.net[u],out.hit[u]])
                trial=permutation(metrics,f['back'][u],db.year[e.t[u]]*2+up[u])
                if trial:
                    emit('ldSwitchNull',period=pr,case=mode,mode=group,**trial)
            bands(bank,mode,(a,b))


def placebo(db,row,flag,span,r,pr,reps=180):
    """Randomly assign the same promotion count on each active B day."""
    a,b=span
    t=np.array([i for i in range(a,b) if row[i]],int)
    x=np.asarray([row[i] for i in t])
    count=flag[x].sum(1)
    assert x.ndim==2
    rng=np.random.default_rng(81474+a)
    eligible=[[] for _ in db.dates]
    result=[]
    for _ in range(reps):
        ranks=rng.random(x.shape).argsort(1)
        pick=(ranks<count[:,None])
        order=np.argsort(~pick,kind='stable',axis=1)
        positions=np.take_along_axis(x,order,axis=1)
        for d,v in zip(t,positions):
            eligible[d]=v.tolist()
        book=replay(db,Strategy(eligible),span,TESTS['strict'])
        m=book.metrics()
        result.append([m['cagr'],m['dd'],sum(tr.pnl<=-.08 for tr in book.trades)])
    m=details(r)
    values=np.array(result)
    actual=np.array([m['cagr'],m['dd'],m['deep']])
    emit('ldSortNull',period=pr,mode='low_triple',reps=reps,times=(count>0).sum(),
         obs=actual,bounds=np.percentile(values,[5,50,95],axis=0),
         asGood=((values-actual)*np.array([1,1,-1])>=-1.e-8).sum(0))


def accounting(db,top,low,table,dates,periods):
    base=indicators(table[:,0],dates[db.t])
    choices={'triple':base['triple'],'lag':indicators(table[:,1],dates[db.t])['triple'],
             'quarter':base['triple']&~base['annual'],'back':base['back']}
    groups={'B':top,'low':low}
    for label,rows in list(groups.items()):
        for name,flag in choices.items():
            groups[label+'_'+name]=arrange(rows,flag)
    for pr in ('pool','pre','test'):
        span=periods[pr]
        for case in ('strict','capped'):
            spec=TESTS[case]
            books={}
            pairs=[]
            for label,orders in groups.items():
                z=books[label]=replay(db,Strategy(orders),span,spec)
                reconcile(db,z,spec)
                emit('ldSort',period=pr,case=case,mode=label,**details(z))
                if '_' in label:
                    control=label.split('_')[0]
                    pairs.append((label,control))
                    emit('ldSortYears',period=pr,case=case,mode=label,control=control,
                         **calendar_stress(db,z,books[control]))
            if case=='strict':
                mat=np.stack([np.log1p(q.series()) for q in books.values()],axis=1)
                for d in (20,60):
                    for item in effects(mat,z.length,list(books),pairs,d,5000):
                        emit('ldSortCI',period=pr,block=d,**item)
                if pr in ('pool','test'):
                    placebo(db,low,choices['triple'],span,books['low_triple'],pr)


def carry(db,span,e,keep,rank,top,low):
    """All entry rules identical. All samples require twenty future dates."""
    rules={'peak':PRIMARY,'fixed':FIXED,'free10':replace(FIXED,gain=100.),
           'free20':replace(FIXED,gain=100.,days=20),
           'thirty':replace(FIXED,gain=.30,days=20),
           'nostop':replace(FIXED,gain=100.,stop=.99)}
    outcomes={k:play(db,e,r) for k,r in rules.items()}
    hard={k:play(db,e,costlier(r)) for k,r in rules.items()}
    for pr in ('test','pre','since','pool'):
        a,b=span[pr]
        for name,sel in keep.items():
            picks=instructions(db,e,sel,rank)
            flags=sel&(e.t>=a)&(e.t+20<=b)
            idx=flags&outcomes['fixed'].fill
            if idx.sum()<10:
                continue
            base=outcomes['fixed'].net[idx]
            for case,rule in rules.items():
                z=outcomes[case]
                assert np.array_equal(idx,flags&z.fill)
                score=event_summary(e,z,sel,(a,b),20)
                score.update(summary(db,e,sel,z,(a,b),20))
                score['stress']=event_summary(e,hard[case],sel,(a,b),20,ci=False)['ev']
                v=100*(z.net[idx]-base)
                matrix=np.zeros((b-a+1,2))
                np.add.at(matrix,e.t[idx]-a,np.column_stack([np.ones(len(v)),v]))
                for d in (20,60):
                    draw=circular_sum(matrix,d,5000,94465+d+a)
                    valid=draw[:,0]>0
                    score['deltaCI'+str(d)]=np.percentile(draw[valid,1]/draw[valid,0],[2.5,97.5])
                emit('ldCarry',period=pr,case=case,mode=name,delta=v.mean(),
                     symbols=len(np.unique(e.sid[idx])),**score)
                if pr not in ('test','since') or name not in ('core','main') or case=='nostop':
                    continue
                for group,book in [('B',top),('low',low)]:
                    ref,_=simulate(db,(a,b),book,e,picks,'B',rule,z)
                    rr,attr=reserve(db,(a,b),book,e,picks,rule,z)
                    emit('ldCarryBook',period=pr,case=case,mode=name,base=group,**record(rr),
                         **attr,**gap(rr,ref))


def study(db):
    table=np.memmap(db.root/'statements',dtype='f8',mode='r').reshape(-1,2,WIDTH)
    dates=np.array([ordinal(v) for v in db.dates])
    assert len(table)==db.n
    tr=leadership(db)
    p=retests(db,tr,inverse(db))
    e=p.e
    ctx,up=additions(db,p)
    sector=np.memmap(db.root/'peers',dtype='f8',mode='r').reshape(-1,3)[:,0]
    quiet=p.masks['quiet']
    spans=calendar(db)
    spans['since']=db.span(2020,2026)
    turnover(db,e.subset(quiet),up[quiet],sector,table,dates,spans)
    top=prepare(db)
    low=low_atr(db,top)
    accounting(db,top,low,table,dates,spans)
    x,seq=special(db,tr,p)
    out,y=labels(db,e,FIXED)
    fit=annual(db,e,np.column_stack([x,ctx]),seq,y,out,FIXED,tag='fixed_main',years=range(2019,2027))
    q=prior_quantile(e.t,fit.raw['joint'][:,0],db.year[e.t],db)
    core=quiet&up
    keep=dict(core=np.ones(core.sum(),bool),main=q[core],rest=~q[core])
    carry(db,spans,e.subset(core),keep,p.rank[core],top,low)
