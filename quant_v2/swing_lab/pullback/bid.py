"""A fixed 2% bid is a secondary hypothesis. Missed buys tie up their slot."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..shortlist import prepare
from ..rebuild.validation import circular_sum
from .walk import walk
from .orders import LIMIT
from .outcomes import play,PRIMARY
from .report import masks
from .metrics import describe,blocks
from .book import instructions,simulate,record,gap

CASES = {'bid2':LIMIT,'open':PRIMARY,
         'bid1':replace(LIMIT,discount=.01),'bid3':replace(LIMIT,discount=.03),
         'mid':replace(LIMIT,slip=.0015,through=.0015,extra_stop=.001),
         'hard':replace(LIMIT,slip=.002,through=.002,extra_stop=.002,cut=1.),
         'stop3':replace(LIMIT,stop=.03),'optimistic':replace(LIMIT,favorable_entry=True)}


def opportunity(e,base,choice,mask,span):
    """One equal nominal amount per offer, unexecuted orders earn zero.
    Pair by signal and require full follow-up, including for unfilled orders.
    """
    use = mask & base.mature & choice.mature
    if not use.any():
        return dict(offers=0,both=0,openonly=0,bidonly=0,perOrder=[None]*3,ci=[[None]*3]*2)
    both = use & base.fill & choice.fill
    z = np.zeros((span[1]-span[0]+1,4))
    o = np.nan_to_num(base.net[use])
    b = np.nan_to_num(choice.net[use])
    np.add.at(z,e.t[use]-span[0],np.column_stack([np.ones(len(o)),o,b,b-o]))
    draw = circular_sum(z,20,5000,80001+span[0])
    values = 100*draw[:,1:]/np.maximum(1.,draw[:,:1])
    return dict(offers=use.sum(),both=both.sum(),openonly=(use&base.fill&~choice.fill).sum(),
                bidonly=(use&choice.fill&~base.fill).sum(),perOrder=100*z[:,1:].sum(0)/use.sum(),
                ci=np.percentile(values,[2.5,97.5],axis=0))


def check(db,fit,tag,top):
    e = fit.e
    use = masks(db,fit)['q90']
    candidates = instructions(db,e,use,fit.raw['joint'][:,0])
    spans = [('dev',(2019,2023)),('whole',(2019,2026)),('test',(2024,2026))]
    windows = spans + [(str(i),(i,i)) for i in range(2019,2027)]
    material = {k:play(db,e,r) for k,r in CASES.items()}
    for period,years in windows:
        span = db.span(*years)
        cohort = (e.t>=span[0])&(e.t<=span[1])&use
        emit('pbOffer',group=tag,period=period,**opportunity(e,material['open'],
                                                            material['bid2'],cohort,span))
        for name in (CASES if period in ('test','dev','whole') else ('bid2','open')):
            out = material[name]
            emit('pbBid',group=tag,period=period,mode=name,**describe(out,cohort),
                 **blocks(e,out,cohort,span,20))
        if period not in ('dev','test','whole'):
            continue
        ref,_ = simulate(db,span,top,e,candidates,'B')
        for name,rule in CASES.items():
            for order in (('dip','last') if name in ('bid2','open') else ('dip',)):
                z,detail = simulate(db,span,top,e,candidates,order,rule,material[name])
                diff = gap(z,ref) if order=='last' else {}
                emit('pbBidBook',group=tag,period=period,case=order,mode=name,
                     **record(z),**detail,**diff)


def study(db):
    top = prepare(db)
    for tag,kwargs in [('bid',{}),('newBid',dict(seeds=(10711,53291),shift=211009))]:
        r = walk(db,tag,rule=LIMIT,controls=False,**kwargs)
        check(db,r,tag,top)
