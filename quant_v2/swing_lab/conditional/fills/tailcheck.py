"""Calendar-paired risk controls and actual early-sales accounts."""
import numpy as np
from ...evaluate import emit
from ...data import HOLD
from ...shortlist import prepare
from ..statistics import period
from .execution import plan
from .hold_trials import Paths,WINDOWS,held_ids,tables,account_set,attribute
from .hold_points import dashboard
from .hold_learning import AGE,make
from .tailtest import amounts,fit,evaluate,ORIGINAL,CAPITAL


def register(paths,s,table,ev):
    lookup={r.i:r.j for r in paths.traces.values() if any(e.age==AGE for e in r.days)}
    ids=np.array([lookup.get(i,-1) for i in s.indices])
    modes=['standard']
    def add(k,flag):
        view=np.zeros((len(paths.s.ids),HOLD),bool)
        view[ids[flag&(ids>=0)],AGE-1]=True
        paths.add(k,view)
        modes.append(k)
    add('ai_blend',ev<0)
    for key,h in ((ORIGINAL,.15),(CAPITAL,.30)):
        params=table[key]
        for module in ('blend','structure','price','full'):
            add(key+'_'+module,params[module]>=h)
        add(key+'_20',params['blend']>=.20)
        add(key+'_negative',(params['blend']>=h)&(ev<0))
    return modes


def experiment(paths,s,targets,forecast,ev,tag):
    modes=register(paths,s,forecast,ev)
    pairs=[(q+'_blend',q+'_'+p) for q in (ORIGINAL,CAPITAL) for p in ('structure','price','full')]
    pairs.append((ORIGINAL+'_blend',CAPITAL+'_blend'))
    for p,w in WINDOWS.items():
        span=period(paths.db,w)
        meta=dict(period=p,group=tag,overlay='solo',entry='B')
        books=account_set(paths,None,modes,span,meta,pairs=pairs,
            curves=modes if tag=='regular' and p=='main' else ())
        baseline=books['standard']
        for k in modes[1:]:
            emit('rsAttribution',**meta,mode=k,**attribute(paths,baseline,books[k],k))
        if tag!='regular':continue
        for pool in ('funded','offers'):
            ids=None if pool=='offers' else held_ids(paths.db,baseline)
            evaluate(s,forecast,targets,span,ids,dict(period=p,pool=pool))


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    begin=period(db,'all')[0]
    def paths(tag):
        return Paths(db,tables(plan(db,top,tag))['B'],mon,begin,fn=lambda e:{})
    base=paths('regular')
    s=make(base,'B')
    targets=amounts(base,s)
    scores,ev=fit(db,s,targets)
    experiment(base,s,targets,scores,ev,'regular')
    experiment(paths('hard'),s,targets,scores,ev,'hard')
    print('TAILCHECK_READY',flush=True)
