"""Last development experiment. Merge complementary ranks and measure
the cost of committing shares before seeing the execution price.
"""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..stages import low_atr
from .common import truncate, train, development, audit, states, allow, by_day, DEV
from .discovery import normalize
from .book import TESTS, Strategy, replay
from .regimes import policy
from .switch import conditions,switch,rank_lists,Plan
from .specialist import models,rankers
from .robustness import timed,dev_checks
from .transition import alt_scores


def joint(db,scores):
    p=alt_scores(db)
    y=rankers(db,models(db,False))
    d=y['special_mean']
    r=y['special_center']
    q=normalize(db,p['P'])
    together=(q+d)*.5
    return {**scores,**p,'D':d,'R':r,'two':together,
            'conservative':(q+r)*.5,'lagged':(q+2*d)/3,'path':(2*q+d)/3}


def interlace(a,b):
    # Equal priority by rank, de-duplicate at the signal time.
    result=[]
    for x,y in zip(a,b,strict=True):
        keys=dict.fromkeys(i for pair in zip(x,y) for i in pair)
        result.append(list(keys)[:10])
    return result


def scorelists(db,scores):
    lists=rank_lists(db,scores)
    lists['both']=interlace(lists['D'],lists['P'])
    return lists


def entry_checks(db,items):
    for name,spec in items.items():
        for condition in ('std','strict','closing','capped','fixed','cost','hard','lag','break','mature'):
            r=replay(db,spec,db.span(*DEV['dev']),TESTS[condition])
            m=r.metrics()
            emit('rOpen',mode=name,test=condition,**m)


def study(db):
    truncate(db)
    scores=train(db)
    audit(db)
    st=states(db)
    z=joint(db,scores)
    ls=scorelists(db,z)
    focus={'B':Strategy(allow(ls['B'],db.allowed))}
    for key in ['D','P','two','both','conservative','path','lagged']:
        weak,normal=conditions(st)
        gate=weak|normal
        up=weak|(normal&(st['fast']>st['slow']))
        main=allow(ls[key],gate)
        safe=low_atr(db,main)
        hot={j for row,s in zip(main,safe) for j in row if j not in s}
        options={'dual':Strategy(main),'normal':Strategy(allow(ls[key],db.allowed)),
                 'warm':Strategy(allow(main,up)),'low':Strategy(safe),
                 'warmLow':Strategy(allow(safe,up)),
                 'trim':Strategy(main,lambda i,mask=hot:.05 if i in mask else .1),
                 'risk':Strategy(main,lambda i:min(.1,.008/db.stops[i]))}
        for alt in ['H3','D',key]:
            for label,action in [('hold','none'),('exit','both')]:
                p=Plan(alt,key,sell=action)
                options[alt+label+'10']=timed(db,ls,st,p)
                options[alt+label+'20']=switch(db,ls,p,st=st)
        development(db,'merge_'+key,options)
        if key in ['D','P','two','both','conservative']:
            for kind in ['dual','warm','Dexit10','Dhold20','trim']:
                focus[key+'_'+kind]=options[kind]
    focus['P_normal']=Strategy(allow(ls['P'],db.allowed))
    entry_checks(db,focus)
    dev_checks(db,focus)
