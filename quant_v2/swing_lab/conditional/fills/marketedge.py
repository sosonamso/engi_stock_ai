"""Market, timing and exchange controls for the pre-existing B accounts."""
from dataclasses import replace
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..features import features
from ..statistics import period
from ..breadth import market
from ..combination import recovery
from .execution import plan
from .hold_points import dashboard,historical
from .scorevintage import version
from .liquid_scores import flagset,offer
from .contest_books import account,modes
from .contest import bands
from .market_index import (streams,calendar,positions,allocation,attribution,
    rate,annual_cash,months,factor,snapshot,residual_bands)

REPS=4000
ROUTES=dict(B='standard',standard='standard',touch='touch',liquidOpen='liquidOpen',zoneWait='zoneWait',
            reversal='standard',joint='zoneWait')
ERAS={'all':'all','pre':('20160101','20211231'),'main':'main','recent':'test',
      'hist':'hist','y26':('20260101','20261214'),'since19':'ai','early':('20190101','20211231')}
SUPPLEMENT={'main','recent','y26','since19','early'}
SCENARIOS={'normal':('regular','default'),'stress':('hard','default'),
           'auction':('regular','auction'),'equal':('regular','equal')}
REFERENCES=('kospi','kosdaq','mix','half')


def groups(db):
    """Same exposure comparisons for two previous studies."""
    top=prepare(db)
    mon=dashboard(db,top)
    f=features(db)
    hist=[(db.dates[t],db.dates[t+20],int(mon.regime[t]),db.base[db.sl(t)],historical(db,t))
             for t in range(db.days-20) if db.year[t]>=2016]
    z=flagset(db,mon,f,first=2019,points=version(db,mon,hist,'replica'))
    v=market(db,f,f.rsi5)
    ix=np.flatnonzero(f.only&f.rsi5)
    for tag in ('regular','hard'):
        spec=modes(plan(db,top,tag))
        primary=replace(recovery(db,f,v,ix,tag)['ten'],daily=2)
        no=replace(primary,queue=[[] for _ in primary.queue])
        high=offer(z,'liquid',tag).src
        yield tag,spec,{k:no if k=='B' else high if k in ('reversal','joint') else primary for k in ROUTES}


def panel(r,db,market,controls,sources,meta,detail):
    name=meta['mode']
    t,b=r.t0,r.last
    dates=db.dates[t:b+1]
    v=r.metrics()
    assert len(r.trades)>=10 and r.series()[0]==0.
    x=r.series()[1:]
    w,err=positions(db,r,sources)
    w=w[:-1]  # PREVIOUS closing weights only
    assert len(w)==len(x)==len(dates)-1
    shadow=allocation(w,market)[-1]
    h=r.length
    debt=(1-w.sum(axis=1))*annual_cash(dates)
    z=snapshot(x,h)
    if abs(z['cagr']-v['cagr'])>1.e-7 or abs(z['dd']-v['dd'])>1.e-7:raise ValueError('equity')
    emit('rsMarketBook',**meta,**z,orders=r.offered,n=len(r.trades),win=v['win'],trading=v['avg'],
        soldBreak=v['break'],ending=v['end'],twinDD=snapshot(shadow,h)['dd'],
        cash=rate(x+debt,h),cashMirror=rate(shadow+debt,h),
        **attribution(x,w,market,h),error=err)
    for lag in ((20,60) if detail else (20,)):
        emit('rsMarketModel',**meta,lag=lag,**factor(x,market,lag,h))
    controls[name]=x
    controls['ref_'+name]=shadow
    if not detail:return
    flag=market.mean(1)>0
    for i,sel in enumerate([flag,~flag,market[:,0]>0,market[:,0]<=0,market[:,1]>0,market[:,1]<=0]):
        if sel.sum()<10:continue
        emit('rsMarketDays',**meta,bucket=i,days=sel.sum(),actual=100*x[sel].mean(),
             shadow=100*shadow[sel].mean(),mix=100*market[sel].mean(),exposure=100*w[sel].sum(1).mean(),
             weighted=100*(x[sel]-shadow[sel]).sum()/h,positive=100*(x[sel]>0).mean())
    for y in np.unique(db.year[t+1:b+1]):
        sel=db.year[t+1:b+1]==y
        col=lambda v:rate(v[sel],1.)
        p=sel.sum()
        emit('rsMarketYear',**meta,year=y,days=p,active=col(x),twin=col(shadow),
             kospi=100*w[sel,0].mean(),kosdaq=100*w[sel,1].mean(),
             draw=snapshot(x[sel],1.)['dd'],excess=col(x)-col(shadow))


def contrasts(policies):
    pairs=[]
    for k in policies:
        for j in (*REFERENCES,'ref_'+k):
            pairs.append((k,j))
    changes=[]
    for a,b in (('standard','B'),('touch','standard'),('liquidOpen','standard'),
                ('zoneWait','standard'),('zoneWait','touch'),('zoneWait','liquidOpen'),
                ('reversal','standard'),('joint','zoneWait')):
        if a in policies and b in policies:
            pairs.append((a,b))
            changes.append((a,'ref_'+a,b,'ref_'+b))
    return pairs,changes


def run(db,index,spec,arms,label,vol,p):
    span=period(db,ERAS[p])
    a,b=span
    base,market=streams(index[a:b+1])
    controls=base.copy()
    detail=label=='normal'
    keys=[]
    for k,route in ROUTES.items():
        if k in ('reversal','joint') and p not in SUPPLEMENT:continue
        r=account(db,spec,arms[k],route,span,vol)
        meta=dict(period=p,scenario=label,mode=k)
        panel(r,db,market,controls,(spec[route][0],arms[k]),meta,detail)
        keys.append(k)
    h=r.length
    if detail:
        for k,x in base.items():emit('rsMarketBase',period=p,mode=k,**snapshot(x,h))
        dates=db.dates[a:b+1]
        emit('rsMarketSpan',period=p,first=dates[0],last=dates[-1],length=h,days=len(dates)-1)
        for k,x in controls.items():
            emit('rsMarketMonths',period=p,mode=k,path=months(x,dates))
    if not detail and p!='all':return
    names=list(controls)
    pairs,changes=contrasts(keys)
    x=np.log1p(np.column_stack(list(controls.values())))
    for width in ([20,60,120] if detail and p in ('all','main') else [60]):
        for metric,item in bands(x,names,pairs,h,width,REPS):
            emit('rsMarketRange',period=p,scenario=label,metric=metric,block=width,**item)
        for item in residual_bands(x,h,names,changes,width,REPS):
            emit('rsMarketChange',period=p,scenario=label,**item)


def study(db):
    index=calendar(db)
    for tag,spec,arms in groups(db):
        for label,(style,vol) in SCENARIOS.items():
            if style!=tag:continue
            for p in ERAS if label=='normal' else ('all','main','since19','recent'):
                run(db,index,spec,arms,label,vol,p)
