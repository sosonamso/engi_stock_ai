"""Assessment of earnings, sales, margins and coverage. No order output."""
import numpy as np

from ..evaluate import emit
from ..joint.accounts import effects
from ..pullback.evidence import prior_quantile
from ..pullback.inputs import paired
from ..pullback.outcomes import PRIMARY,play
from ..pullback.walk import labels,annual
from ..rebuild.book import Strategy,TESTS,replay
from ..rebuild.settlement import reconcile
from ..shortlist import prepare
from ..stages import low_atr
from .counter import FIXED
from .context import special
from .explain import costlier,additions
from .industry import tags
from .learn import REPEAT
from .releases import WIDTH,ordinal
from .risk import details
from .signals import leadership,inverse,retests,coils
from .statistics import event_summary,observed,samples,family_bounds

WINDOWS={'pre':(2021,2023),'test':(2024,2026),'pool':(2021,2026)}


def indicators(arr,date):
    ts,key,fs,sales,op,eps,prev,e,margin,ds,de=arr.T
    valid=np.isfinite(ts)
    age=date-ts
    assert np.all((age[valid]>0)&(age[valid]<=175))
    growth=(sales>=.15-1.e-9) & (op>0)
    high=(prev>0)&(e>=.25-1.e-9)
    fresh=(eps>0)&(prev<=0)
    return dict(known=valid,unknown=~valid,growth=growth,eps=high,triple=growth&high,
                back=fresh,loss=eps<=0,annual=valid&(key%4==0),
                recent=age<=30,fast=(de>0)&(ds>0)&growth&high,
                accelerating=np.isfinite(de)&np.isfinite(ds))


def formal(arr,dates):
    f=indicators(arr,dates)
    v=f['known']
    test=f['growth']
    high=f['eps']
    quarter=v&~f['annual']
    return dict(known=v,unknown=~v,growth=test,other=v&~test,eps=high,nonEPS=v&~high,
                triple=test&high,notTriple=v&~(test&high),loss=f['loss'],back=f['back'],
                recent=f['recent']&test,quarter=quarter&test,otherQuarter=quarter&~test,
                fast=f['fast'])


def features(arr,dates):
    f=indicators(arr,dates)
    ts,key,fs,sales,op,eps,prev,e,margin,ds,de=arr.T
    x=np.column_stack([*f.values(),fs,sales.clip(-1,2),op.clip(-.5,.5),
                       margin.clip(-.5,.5),prev>0,e.clip(-1,3),ds.clip(-2,2),
                       de.clip(-3,3),(dates-ts)/175])
    return np.nan_to_num(x,nan=0.).astype('f4')


def report(db,core,pats,dates,table):
    for name,pat in pats.items():
        e=pat.e
        groups=(dict(all=pat.masks['all'],power=pat.masks['power'],quiet=pat.masks['quiet'],core=core)
                if name=='retest' else dict(quiet=pat.masks['quiet']))
        for case,rule in [('peak',PRIMARY),('fixed',FIXED)]:
            out=play(db,e,rule)
            stress=play(db,e,costlier(rule))
            for lag,tag in enumerate(('prior','wait5')):
                cuts=formal(table[e.ix,lag],dates[e.t])
                for label,years in WINDOWS.items():
                    span=db.span(*years)
                    bank={}
                    for g,sel in groups.items():
                        for k,v in cuts.items():
                            if lag and k not in ('known','growth','other','eps','triple'):
                                continue
                            mask=sel&v
                            score=event_summary(e,out,mask,span,ci=not lag and label!='pre')
                            if score['n']<10:
                                score={k:score[k] for k in ('signals','completed','n')}
                            else:
                                score['stress']=event_summary(e,stress,mask,span,ci=False)['ev']
                            emit('ldFund',period=label,group=name,case=case,base=g,mode=k,
                                 release=tag,**score)
                            if not lag and label in ('test','pool') and k not in ('known','unknown'):
                                bank[g+'_'+k]=samples(e,out,mask,span)[:,3:]
                    if bank:
                        family_bounds('_'.join((name,case,label)),bank,span,20)


def arrange(row,flag):
    # Stable sort, including all non-qualifiers and missing values.
    return [sorted(v,key=lambda j:-int(flag[j])) for v in row]


def accounts(db,dates,table):
    top=prepare(db)
    low=low_atr(db,top)
    flags=[indicators(table[:,i],dates[db.t]) for i in (0,1)]
    for y in range(2021,2027):
        known=flags[0]['known']
        q=db.year[db.t]==y
        emit('ldFundCoverage',year=y,n=q.sum(),late=(q&flags[1]['known']).sum(),
             cfs=(q&known&(table[:,0,2]>0)).sum(),counts={k:(q&v).sum() for k,v in flags[0].items()})
    trials={}
    pairs=[]
    for prefix,base in [('B',top),('low',low)]:
        trials[prefix]=base
        for name in ('growth','eps','triple'):
            label=prefix+'_'+name
            trials[label]=arrange(base,flags[0][name])
            pairs.append((label,prefix))
        trials[prefix+'_lag']=arrange(base,flags[1]['growth'])
        pairs.append((prefix+'_lag',prefix))
    for pr,years in WINDOWS.items():
        for test in ('strict','capped'):
            books={}
            spec=TESTS[test]
            for name,row in trials.items():
                r=replay(db,Strategy(row),db.span(*years),spec)
                reconcile(db,r,spec)
                books[name]=r
                emit('ldFundBook',period=pr,case=test,mode=name,
                     qualified=sum(flags[0]['growth'][v.ix] for v in r.trades),
                     covered=sum(flags[0]['known'][v.ix] for v in r.trades),**details(r))
            if test=='strict':
                log=np.column_stack([np.log1p(v.series()) for v in books.values()])
                for d in (20,60):
                    for row in effects(log,r.length,list(books),pairs,d,5000):
                        emit('ldFundCI',period=pr,block=d,**row)


def training(db,dates,xbrl,tr,p,core):
    e=p.e
    x,seq=special(db,tr,p)
    a,_=additions(db,p)
    z=features(xbrl[e.ix,0],dates[e.t])
    field=np.column_stack([x,a,z])
    blank=field.copy()
    blank[:,-z.shape[1]:]=0.
    obj,y=labels(db,e,FIXED)
    hard=play(db,e,costlier(FIXED))
    probability={}
    for group,design in [('fund',field),('blank',blank),('fundFresh',field),('blankFresh',blank)]:
        cfg=REPEAT if group.endswith('Fresh') else {}
        fit=annual(db,e,design,seq,y,obj,FIXED,years=range(2019,2027),tag=group,**cfg)
        prob=fit.prob['joint'][:,0].copy()
        probability[group]=prob
        sel=prior_quantile(e.t,fit.raw['joint'][:,0],db.year[e.t],db)
        for pr,years in WINDOWS.items():
            span=db.span(*years)
            for name,v in [('q90',sel),('intersection',sel&core),('p55',prob>=.55)]:
                z0=event_summary(e,obj,v,span)
                if z0['n']>=10:
                    z0['stress']=event_summary(e,hard,v,span,ci=False)['ev']
                else:
                    z0={k:z0[k] for k in ('signals','completed','n')}
                emit('ldFundPolicy',group=group,mode=name,period=pr,**z0)
        del fit
    for pr,years in WINDOWS.items():
        span=db.span(*years)
        w,ss=observed(e,obj,span)
        for suffix in ('','Fresh'):
            for name,v in [('all',w&ss.fill),('known',w&ss.fill&np.isfinite(xbrl[e.ix,0,0]))]:
                values=np.column_stack([probability[k+suffix][v] for k in ('fund','blank')])
                pt,delta,ci,d=paired(e.t[v],span,values,ss.hit[v])
                emit('ldFundScore',period=pr,mode=name,group='fund'+suffix,n=v.sum(),days=d,
                     point=pt,diff=delta[:,1],ci20=ci[0][:,1],ci60=ci[1][:,1])


def study(db):
    dates=np.array([ordinal(day) for day in db.dates])
    table=np.memmap(db.root/'statements',dtype='f8',mode='r').reshape(-1,2,WIDTH)
    assert len(table)==db.n
    tr=leadership(db)
    p=retests(db,tr,inverse(db))
    flags=tags(db)[1]
    core=p.masks['quiet']&flags['peers'][1][p.e.ix]
    accounts(db,dates,table)
    report(db,core,dict(retest=p,coil=coils(db,tr)),dates,table)
    training(db,dates,table,tr,p,core)
