"""Manual launch, pivot, and retest comparisons on unchanged transaction costs."""
import numpy as np
from ..data import L
from ..evaluate import emit
from ..pullback.book import simulate, instructions, gap
from ..pullback.outcomes import play, PRIMARY
from ..rebuild.book import TESTS, Strategy, replay, record
from ..rebuild.settlement import reconcile
from ..rebuild.validation import monthly
from ..shortlist import prepare
from ..stages import low_atr
from .signals import leadership, original, retests, coils, follow, inverse
from .statistics import (PERIODS, YEARS, event_summary, samples, contrast,
                         family_bounds, alternatives, variant)


def variants(db, tr):
    rev = inverse(db)
    r = retests(db,tr,rev)
    v = coils(db,tr)
    return dict(legacy=original(db,tr), retest=r, reclaim=follow(db,tr,rev,r,'reclaim'),
                coil=v, cross=follow(db,tr,rev,v,'break'))


def policies(top,low):
    return {'solo':(top,'dip'), 'Bfill':(top,'last'), 'lowFill':(low,'last')}


def cash(db,refs,top,low,tag,pattern,chosen,score,out,*,rule=PRIMARY,case='base',
         spans=None,prefix='ldBook'):
    e = pattern.e
    orders = instructions(db,e,chosen,score)
    for pr in (spans or ('test','dev','whole')):
        span = db.span(*PERIODS[pr])
        for mode,(base,priority) in policies(top,low).items():
            r,extra = simulate(db,span,base,e,orders,priority,rule,checks=out)
            origin = refs[pr]['low' if mode=='lowFill' else 'B']
            emit(prefix,group=tag,period=pr,mode=mode,case=case,
                 **record(r),**extra,**gap(r,origin),
                 month=monthly(db,r) if case=='base' and pr=='test' else [])


def benchmark(db,top,low,spans=('test','dev','whole'),key='strict',prefix='ldBase'):
    results = {}
    for pr in spans:
        span = db.span(*PERIODS[pr])
        results[pr] = {}
        for label,row in [('B',top),('low',low)]:
            spec = TESTS[key]
            r = replay(db,Strategy(row),span,spec)
            reconcile(db,r,spec)
            results[pr][label] = r
            emit(prefix,group=label,period=pr,case=key,**record(r),month=monthly(db,r))
    return results


def study(db):
    tr = leadership(db)
    emit('ldUniverse',valid=tr.valid.sum(),trend=tr.trend.sum(),launch=tr.launch.sum(),
         stage=(tr.launch&tr.trend).sum(),power=(tr.launch&tr.trend&(db.x[:,40]>=1.5)).sum())
    top = prepare(db)
    low = low_atr(db,top)
    refs = benchmark(db,top,low)
    bank = {pr:{} for pr in ('test','dev','whole')}
    for tag,pattern in variants(db,tr).items():
        e, masks = pattern.e, pattern.masks
        assert np.all(e.t[:-1]<=e.t[1:]) and np.array_equal(db.t[e.ix],e.t)
        out = play(db,e)
        focus = masks['launch' if tag=='cross' else 'quiet']
        for pr,period in {**PERIODS,**YEARS}.items():
            span = db.span(*period)
            for key,flag in masks.items():
                if pr in YEARS and key not in ('all','quiet','launch'):
                    continue
                emit('ldEvent',group=tag,period=pr,mode=key,
                     **event_summary(e,out,flag,span,ci=pr in PERIODS))
            if pr in bank:
                mat = samples(e,out,focus,span)
                bank[pr][tag] = mat[:,3:]
                for n in (20,60):
                    emit('ldMatch',group=tag,period=pr,block=n,**contrast(mat,span,n))
                if tag=='legacy':
                    bank[pr]['unfiltered'] = mat[:,:3]
        for key,(rule,line) in alternatives(db,e).items():
            variant(db,e,focus,tag,rule,key,line=line)
        # A prior low, fixed at decision time. The stop is clipped to 2-6%.
        recent = db.lut[e.t[:,None]+np.arange(-2,1), e.sid[:,None]]
        support = db.tape[recent,L].min(1)*.997
        variant(db,e,focus,tag,PRIMARY,'support',line=support)
        cash(db,refs,top,low,tag,pattern,focus,pattern.rank,out)
        cash(db,refs,top,low,tag,pattern,masks['all'],pattern.rank,out,case='wide')
    for pr,b in bank.items():
        for length in (20,60):
            family_bounds(pr,b,db.span(*PERIODS[pr]),length)
