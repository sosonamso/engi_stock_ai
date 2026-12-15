"""Development-only checks on the regime-specific, lag-aware signal.
Leave all 2024+ outcome checks to a later, frozen protocol.
"""
from dataclasses import replace
import numpy as np

from ..account import Rule
from ..data import O,C,RAW
from ..evaluate import emit
from ..stages import low_atr
from .book import replay,Strategy,TESTS
from .common import train,truncate,top,allow,audit,development,states,DEV
from .discovery import normalize
from .specialist import collect_moments,models,rankers
from .robustness import dev_checks,timed
from .switch import Plan,conditions,switch,rank_lists

NEIGHBORS={'half2':dict(half_life=2.),'half4':dict(half_life=4.),
           'prior5':dict(mix=.5),'prior9':dict(mix=.9),
           'ridge6':dict(ridge=.06),'ridge24':dict(ridge=.24)}


def specialist(db,neighbors=True):
    cache=collect_moments(db,False)
    fit=models(db,False,history=cache)
    z=rankers(db,fit)
    scores={'D':z['special_mean'],'robust':z['special_center'],'pooled':z['pooled_mean'],
            'conserve':z['special_safety'],'jointWin':z['special_agree']}
    if neighbors:
        for label,params in NEIGHBORS.items():
            fit=models(db,False,history=cache,trace=False,**params)
            scores[label]=normalize(db,fit['special'][:,1])
        scores['ens']=sum(scores[k] for k in ['D',*NEIGHBORS])/7
    return scores


def blueprint(db,score,gate='dual',low=.45):
    a,b=db.breadth.T
    rows=top(db,score)
    weak=(b<low)&(np.r_[0,np.diff(a)]>0)
    trend=(a>=.5)
    if gate=='warm':trend &= a>b
    elif gate=='cold':trend[:]=False
    elif gate=='strong':trend &= b>.65
    elif gate!='dual':raise ValueError(gate)
    return Strategy(allow(rows,weak|trend))


def capacity(db,items):
    for name,spec in items.items():
        for key in ['std','strict','hard']:
            r=replay(db,spec,db.span(*DEV['dev']),TESTS[key])
            adv=np.expm1([db.x[tr.ix,44] for tr in r.trades])
            stops=np.array([db.stops[tr.ix] for tr in r.trades])
            q=np.array([tr.cost for tr in r.trades])/adv
            pnl=np.array([tr.pnl for tr in r.trades])*100
            price=np.array([db.tape[db.lut[tr.day,db.sid[tr.ix]],RAW] for tr in r.trades])
            a=r.metrics()
            groups={}
            for label,field,levels in [('traded',adv,[5.e9,1.e10,3.e10]),
                                       ('raw',price,[1000,2000,5000]),
                                       ('risk',stops,[.06,.10,.12])]:
                segments=np.searchsorted(levels,field,side='right')
                groups[label]=[]
                for k in range(len(levels)+1):
                    sample=pnl[segments==k]
                    groups[label].append([len(sample),sample.mean() if len(sample) else None,sample.sum()/len(pnl)])
            emit('rSize',mode=name,test=key,n=len(q),part=100*np.percentile(q,[10,50,90,99]),
                 cap=(q>.005).sum(),segments=groups,cagr=a['cagr'],dd=a['dd'])


def checks(db,score,st,gate):
    a,b=db.breadth.T
    weak,_=conditions(st)
    normal=db.allowed if gate=='dual' else db.allowed&(a>b)
    allowed=weak|normal
    wide=db.top(score,allowed=allowed,n=25)
    rows=[r[:10] for r in wide]
    safe=low_atr(db,rows)
    high={i for row,low in zip(rows,safe) for i in row if i not in low}
    items={'base':Strategy(rows),'safe':Strategy(safe),
           'trim':Strategy(rows,cap=lambda i:.05 if i in high else .10),
           'loss':Strategy(rows,rule=lambda i:Rule(stop_factor=min(1.,.08/db.stops[i]))),
           'reduce':Strategy(rows,cap=.08),
           'quiet':Strategy(rows,cap=lambda i:.10 if weak[db.t[i]] else .05),
           'small':Strategy(rows,cap=lambda i:.10 if db.x[i,32]<=.075 else .05)}
    for r in [.006,.008,.010]:
        items['risk'+str(r)]=Strategy(rows,cap=lambda i,v=r:min(.1,v/db.stops[i]))
    for code,bars in [('vol4',lambda i:db.x[i,32]<=.04),('vol6',lambda i:db.x[i,32]<=.06),
                      ('vol8',lambda i:db.x[i,32]<=.08),('amt50',lambda i:db.x[i,44]>=np.log1p(5e9)),
                      ('amt100',lambda i:db.x[i,44]>=np.log1p(1e10))]:
        items[code]=Strategy([[i for i in r if bars(i)][:10] for r in wide])
    prior=db.tape[db.lut[db.t,db.sid]]
    last=prior[:,C]*prior[:,RAW]/prior[:,O]
    for floor in (1000,2000,5000):
        items['price'+str(floor)]=Strategy([[i for i in r if last[i]>=floor-.01][:10] for r in wide])
    for r in (.003,.005,.01):
        cap=replace(TESTS['std'],participation=r)
        spec=items['base']
        for c in [1e7,1e8,3e8]:
            x=replay(db,spec,db.span(*DEV['dev']),cap,c)
            emit('rAdv',mode=gate,part=r,capital=c,**x.metrics())
    for n in [2,4,6]:
        items['ramp'+str(n)]=Strategy(rows,daily=n)
    p=Plan('D','D',gate='standard' if gate=='dual' else 'better')
    ls={'D':rows}
    for tag,config in [('exit',p),('noexit',replace(p,sell='none')),('stop',replace(p,sell='loss')),
                       ('risk',replace(p,throttle='risk')),('safe',replace(p,safe='both'))]:
        items[tag+'10']=timed(db,ls,st,config)
        items[tag+'20']=switch(db,ls,config,st=st)
    return items


def study(db):
    truncate(db)
    scores=train(db)
    audit(db)
    specs=specialist(db)
    focus={'B':Strategy(db.top(scores['B']))}
    st=states(db)
    for gate in ['dual','warm','cold','strong']:
        choices={k:blueprint(db,z,gate) for k,z in specs.items()}
        development(db,'stability_'+gate,choices)
        if gate in ('dual','warm'):
            risk=checks(db,specs['D'],st,gate)
            development(db,'risk_'+gate,risk)
            for name in ['base','trim','risk0.008','price2000','amt50','exit10','exit20','noexit10']:
                focus[gate+name]=risk[name]
            focus[gate+'ensemble']=choices['ens']
        else:
            focus[gate]=choices['D']
    # Change the 45% assignment for both training and orders, holding model settings fixed.
    cases={}
    for cut in [.35,.40,.50,.55]:
        hist=collect_moments(db,False,low=cut)
        fit=models(db,False,history=hist,trace=False)
        z=normalize(db,fit['special'][:,1])
        for gate in ['dual','warm']:
            cases[gate+str(cut)]=blueprint(db,z,gate,cut)
    development(db,'split',cases)
    capacity(db,{k:focus[k] for k in ['B','dualbase','warmbase','dualtrim','dualrisk0.008']})
    dev_checks(db,focus)
