"""Exploratory response to the risk and upside gap of B's two volatile names.

The split is the existing ATR screen at the SIGNAL date. Entry order and slot
count remain unchanged. No additional ranking, fit or post-entry switching.
"""
import numpy as np
from .account import EXITS,matched
from .stages import STAGES,describe,execute,low_atr,fixed_result,COSTS
from .shortlist import prepare
from .vintage import COMPARE
from .evaluate import emit

RULES = dict(STAGES,all30=EXITS['tp30'])
# (low eight target, high two target, maximum new weight for each high name)
SPECS = {
    'high10':('all15','all10',.1),'high13':('all15','all13',.1),
    'high30':('all15','all30',.1),'highSplit':('all15','half15',.1),
    'halfSize':('all15','all15',.05),'halfSize30':('all15','all30',.05),
    'low10':('all10','all15',.1),'low13':('all13','all15',.1)
}


def partition(db,top):
    high = np.zeros(db.n,bool)
    safe = low_atr(db,top)
    for row,left in zip(top,safe):
        drop = [i for i in row if i not in left]
        assert len(drop)==(2 if row else 0)
        high[drop] = True
    return high


def policy(high,spec):
    lo,hi,weight = SPECS[spec]
    def rule(i):
        return RULES[hi if high[i] else lo]
    def unit(i):
        return weight if high[i] else .1
    return rule,unit


def volatility(db):
    top = prepare(db)
    high = partition(db,top)
    for w in COMPARE:
        core = w in ('long','main','full')
        a,b = db.span(*COMPARE[w])
        if core:
            ref = execute(db,top,w)
            flags = np.array([high[t.ix] for t in ref.trades])
            values = {k:matched(db,ref,r) for k,r in RULES.items()}
            for key,y in values.items():
                for level,group in [('high',flags),('low',~flags)]:
                    emit('sleeve',mode=key,level=level,period=w,n=group.sum(),
                         avg=100*y[group].mean(),win=100*(y[group]>0).mean(),
                         tail=100*(y[group]<=-.08).mean())
        for name,(lo,hi,weight) in SPECS.items():
            rule,unit = policy(high,name)
            for case in (COSTS if core else ['std']):
                r = execute(db,top,w,case,rule,unit=unit)
                data = describe(db,r,core and case=='std')
                # Count actual target fills, including the first half of split exits.
                data['firstHit'] = sum(tr.reason=='target' or
                    (len(rule(tr.ix).levels)>1 and tr.qty>=2 and
                     tr.peak >= rule(tr.ix).levels[0][0]*(1+COSTS[case].through)-1.e-10)
                    for tr in r.trades)
                if core and case=='std':
                    data['fixed'] = fixed_result(ref,np.where(flags,values[hi],values[lo]))
                emit('result',task='volatility',mode=name,period=w,exitRule=hi,test=case,
                     signalDays=sum(bool(row) for row in top[a:b]),lowExit=lo,cap=weight,
                     volatile=sum(high[t.ix] for t in r.trades),**data)
