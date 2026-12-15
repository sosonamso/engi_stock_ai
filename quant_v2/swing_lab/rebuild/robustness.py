"""Pre-boundary stability of price forecasting and combining entry opportunities."""
from dataclasses import replace
import numpy as np

from ..four_windows import windows,stats
from ..evaluate import emit
from ..stages import low_atr
from .book import Strategy, replay, TESTS
from .common import allow,top,states,train,truncate,audit,development,DEV
from .horizon_fit import estimate,OBJECTIVES
from .market import forecasts
from .discovery import normalize
from .switch import Plan,conditions,rank_lists,switch
from .regimes import policy

NEAR={'short':(2.,.10),'slow':(4.,.10),'light':(3.,.05),'heavy':(3.,.20)}


def forecast_set(db,full=True):
    alt=estimate(db,parts=('noGraph','noPath','union') if full else ('union',),variants=NEAR)
    idx=OBJECTIVES.index('payoff')
    data={k:alt[k] for k in NEAR}
    data['P']=alt['union'][:,idx]
    data['average']=sum(normalize(db,a) for a in data.values())/len(data)
    z=normalize(db,alt['union'])
    data['S']=z[:,3:6].mean(1)
    data['E']=z[:,:6].mean(1)
    data['PH']=normalize(db,data['P'])+normalize(db,db.windows['H3'])
    if full:
        data.update({k:alt[k][:,idx] for k in ('noGraph','noPath')})
    return data


def timed(db,lists,st,plan,life=10):
    # No extra overnight on the contractual 20th day. At a shorter horizon
    # schedule the sell on that day's close for the following open.
    base=switch(db,lists,plan,st=st)
    cold,_=conditions(st,plan.low,plan.gate)
    def action(lot,t,price,age):
        if cold[db.t[lot.ix]] and age>=life:
            return 'rotate'
        return base.policy(lot,t,price,age)
    return replace(base,policy=action)


def window_rows(db,items,spans,execution=TESTS['std']):
    data=[]
    for a,b in spans:
        result=replay(db,items,(a,b),execution)
        wealth=result.nav
        data.append([100*(wealth[-1]/wealth[0]-1),
                     100*(wealth/np.maximum.accumulate(wealth)-1).min(),
                     len(result.trades),100*result.exposure.mean()])
    return np.array(data)


def perturb(db,name,strategy,span,draws):
    start,end=span
    values=[]
    for miss in draws:
        r=replay(db,strategy,span,skip=miss)
        a=r.metrics()
        values.append([a['cagr'],a['dd']])
    emit('rPerturb',mode=name,n=len(draws),period=db.dates[start][:4],
         q=np.percentile(values,[10,50,90],axis=0))


def dev_checks(db,items):
    # New starts do not inherit a previous portfolio. Do not optimize on 2024+.
    assert next(iter(items))=='B' and db.year.max()==2023
    for n in [12,24]:
        spans=windows(db.dates,n,first='201601',through='202312')
        for k,spec in items.items():
            values=window_rows(db,spec,spans)
            if k=='B':ref=values
            emit('rRestart',months=n,mode=k,**stats(values,ref))
    draws=np.random.default_rng(3985).uniform(size=(24,db.days))<.05
    for k,v in items.items():
        perturb(db,k,v,db.span(*DEV['dev']),draws)


def study(db):
    truncate(db)
    scores=train(db)
    audit(db)
    st=states(db)
    extra=forecast_set(db)
    lists=rank_lists(db,dict(**scores,**extra))
    books={key:Strategy(allow(ls,db.allowed)) for key,ls in lists.items()}
    development(db,'regularity',books)
    weak,_=conditions(st)
    combo={}
    for name in ['B','H3','P','S','average','PH']:
        for size in ['none','risk']:
            config=dict(normal=name,throttle=size)
            for rule,sell in [('Hold','none'),('Brake','both')]:
                combo[name+'_'+rule+'_'+size]=timed(db,lists,st,Plan(**config,sell=sell))
            combo[name+'_Hot_'+size]=timed(db,lists,st,Plan(**config,sell='none',gate='strong'))
        # High participation states, distinct from the ordinary B filter.
        strong=db.allowed&(st['slow']>.65)
        combo[name+'_high']=timed(db,{**lists,name+'trend':allow(lists[name],strong)},
                                  st,Plan(normal=name+'trend',sell='none'))
        combo[name+'_weak']=Strategy(allow(lists[name],weak),policy=policy(clock=10))
    development(db,'tenDayRecovery',combo)
    climate,y=forecasts(db)
    yes=db.allowed
    p=climate['consensus']
    keep={}
    for code in ['P','S','average','H3']:
        wide=lists[code]
        for name,gate in [('mixed', (yes&(p>-.4))|(p>=0)),
                          ('enter', p>=.4),('permit',yes|(p>.4)),
                          ('rebound', (yes&(p>-.4))|weak),
                          ('extreme',climate['extended']>.8)]:
            keep[code+'_'+name]=Strategy(allow(wide,gate))
            keep[code+'_'+name+'8']=Strategy(allow(low_atr(db,wide),gate))
    development(db,'forecastTiming',keep)
    focus={k:books[k] for k in ['B','P','S','H3','E','average','PH','noGraph','noPath']}
    for code in ['B','H3','P','S','average']:
        focus[code+'Hold']=combo[code+'_Hold_none']
        focus[code+'Brake']=combo[code+'_Brake_none']
        focus[code+'Hot']=combo[code+'_high']
        focus[code+'Cold']=combo[code+'_weak']
    dev_checks(db,focus)
