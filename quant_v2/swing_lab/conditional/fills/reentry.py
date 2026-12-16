"""Do repeated B offers and an actual second buy have the same value?"""
from dataclasses import replace
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ...joint.accounts import effects
from ..ledger import simulate,metrics
from ..statistics import period
from .execution import plan,recovery_arms
from .hold_points import dashboard
from .hold_trials import Paths,WINDOWS,tables
from .repeats import (PAUSE,SIGNAL,history,observations,account,attribution,
                      observed,strata,frequency)

ERAS={'all':'all','old':'old','prior':'prior',**WINDOWS}
CORE=('standard','stop5','all5','freshFirst','repeatFirst','onlyFresh','onlyRepeat')
MORE=('stop1','stop20','all1','target5','expiry5','loss5','yesterday')


def books(paths,arm,span,d,meta,allrules):
    db=paths.db
    options=CORE+(MORE if allrules else ())
    targets=[(q,'standard') for q in options if q!='standard']
    targets+=[('freshFirst','repeatFirst'),('onlyFresh','onlyRepeat')]
    if allrules and meta['period'] in WINDOWS:
        options+=('drop','review5')
        targets+=[('review5','drop')]
    results={}
    for key in options:
        r=account(paths,arm,span,d,key)
        results[key]=r
        main=allrules and meta['period']=='all'
        emit('rsReBook',mode=key,**meta,blocked=r.blocked,**metrics(db,r,main))
        if key in ('standard','drop'):
            if allrules or key=='standard':observed(db,r,dict(mode=key,**meta))
            if key=='standard':
                ref=simulate(db,[paths.s]+([arm] if arm else []),span)
                assert len(ref.trades)==len(r.trades)
                np.testing.assert_allclose(ref.nav,r.nav,rtol=0,atol=.01)
            continue
        base='drop' if key=='review5' else 'standard'
        emit('rsReChange',**meta,mode=key,control=base,**attribution(db,results[base],r))
    matrix=np.column_stack([np.log1p(r.series()) for r in results.values()])
    for block in (20,60):
        for q in effects(matrix,ref.length,list(results),targets,block,4000):
            emit('rsReCI',**meta,block=block,**q)
    return results['standard']


def experiment(paths,arm,entry,tag):
    a=paths.db
    d,rank=history(a,paths.s)
    signal=observations(paths,d,rank)
    assert len(rank) and rank.min()==1 and rank.max()<=10
    for p,w in ERAS.items():
        span=period(a,w)
        q=dict(entry=entry,period=p,group=tag)
        main=tag=='regular' and entry=='B'
        if tag=='regular':frequency(signal,span,q,main and p in WINDOWS)
        for g in ('solo','combo'):
            if not main and p not in ('all','recent','main'):continue
            if g=='combo' and p not in ('all','recent','main','y26'):continue
            special=main and g=='solo'
            book=books(paths,arm if g=='combo' else None,span,d,dict(**q,overlay=g),special)
            if special and p in WINDOWS:strata(paths,span,book,d,q)


def study(db):
    top=prepare(db)
    m=dashboard(db,top)
    for tag,arm in recovery_arms(db).items():
        for name,s in tables(plan(db,top,tag)).items():
            paths=Paths(db,s,m,period(db,'all')[0],fn=lambda e:dict(drop=e.alert))
            experiment(paths,replace(arm,daily=2),name,tag)
            del paths
            print('REENTRY_READY',tag,name,flush=True)
