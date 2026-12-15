"""Recovery and normal demand share a cash budget, with entry-specific exits."""
from dataclasses import replace
import numpy as np

from .book import replay, Strategy, TESTS
from .common import development,truncate,train,audit,states,top
from .switch import Plan,switch,rank_lists
from .regimes import policy


def proposals():
    plain=Plan()
    options={'default':plain,'plain':replace(plain,sell='none'),
             'weakOnly':replace(plain,gate='none'),'Bstop':replace(plain,weak='none'),
             'reverse':Plan('B','H3'),'allB':Plan('B','B'),'allH3':Plan('H3','H3')}
    for k,values in dict(low=[.35,.40,.50,.55],gate=['better','strong','broad','gap','fresh'],
                         safe=['weak','normal','both'],throttle=['weak','normal','risk','weakRisk','spike'],
                         sell=['loss','two','fast'],defense=['lost','newLow','stall','fade'],daily=[2,5]).items():
        for v in values:
            options[k+'_'+str(v)]=replace(plain,**{k:v})
    return options


def study(db):
    truncate(db)
    scores=train(db)
    audit(db)
    st=states(db)
    lists=rank_lists(db,scores)
    options=proposals()
    development(db,'primary',{k:switch(db,lists,p,st=st) for k,p in options.items()})
    for label,opts in [('standard',{}),('faster',dict(sell='fast')),('recovery',dict(gate='none'))]:
        selects={}
        for low in [.35,.4,.45,.5,.55]:
            for safe in ('neither','weak','both'):
                for reduction in ('none','risk'):
                    p=Plan(low=low,safe=safe,throttle=reduction,**opts)
                    selects[str(low)+'_'+safe+'_'+reduction]=switch(db,lists,p,st=st)
        development(db,'transition_'+label,selects)
    extended(db,scores,st)


def alt_scores(db,trace=False):
    from .horizon_fit import estimate,OBJECTIVES
    from .discovery import normalize
    outputs=estimate(db,parts=('union',),trace=trace)['union']
    p=outputs[:,OBJECTIVES.index('payoff')]
    z=normalize(db,outputs)
    s=z[:,3:6].mean(1)
    e=z[:,:6].mean(1)
    return dict(P=p,S=s,E=e,PH=normalize(db,p)+normalize(db,db.windows['H3']))


def extended(db,scores,st):
    from .common import by_day
    from ..stages import low_atr
    from .switch import conditions
    extra=alt_scores(db)
    lists=rank_lists(db,{**scores,**extra})
    for weak in ['H3','P','S','E','PH']:
        options={}
        for normal in ['B','P','S','PH','none']:
            if normal=='none' and weak=='H3':continue
            for regime,config in [('hold',dict(sell='none')),('reduce',{}),('safe',dict(safe='both')),
                                  ('risk',dict(throttle='risk')),('better',dict(gate='better'))]:
                if normal=='none' and regime not in ('hold','safe','risk'):continue
                p=Plan(weak,normal,**config)
                options[normal+'_'+regime]=switch(db,lists,p,st=st)
        development(db,'transition_'+weak,options)
    for name,z in extra.items():
        wide=lists[name]
        safe=low_atr(db,wide)
        rank=by_day(db,z)
        options={}
        weak,normal=conditions(st)
        for gate,yes in [('always',np.ones(db.days,bool)),('base',db.allowed),('both',weak|normal)]:
            for roll in [False,True]:
                how=policy(rank,age=3,floor=.7) if roll else None
                for risk,source in [('raw',wide),('safe',safe),('risk',wide)]:
                    cap=(lambda i:min(.1,.008/db.stops[i])) if risk=='risk' else .1
                    options[gate+str(int(roll))+risk]=Strategy(allow(source,yes),cap=cap,policy=how)
        development(db,'reaction_'+name,options)
