"""Compare offer sets and implementable books. Output grouped observations only."""
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ..ledger import simulate
from ..statistics import period
from .marketedge import ERAS
from .seatclock import RANGES
from .learn_outcomes import outcomes,ENTRIES,sources
from .hold_trials import tables
from .execution import plan,recovery_arms
from .deployment import capacity
from .contest import bands
from .nametest import spread

REPS=4000
BASES=('normal','limited','withR','adverse')
STAT='n offered win avg gain loss pf cagr dd total sharpe worstday exposure end break'.split()


def review(db,top,src,entry,last,records=None):
    """Mature candidates with no early filtering by future outcomes."""
    init=src.y.start
    ids=src.ids
    mask=db.t[ids]+HOLD<=last
    assert mask.sum()%10==0 and mask.any()
    # Generate outcome vectors in the original ticket order, restricted to
    # their own decision + 20-day observations. Mask unresolved locks.
    key=ids[mask]
    limited=sources(db,key)[entry]
    x=outcomes(db,limited,entry=='touch')
    assert np.allclose(init.raw[mask],limited.y.start.raw)
    assert np.array_equal(db.t[key],np.repeat(db.t[key[::10]],10))
    if records is not None:
        np.testing.assert_allclose(x.net,records[entry].net[key],atol=1.e-9,rtol=0,equal_nan=True)
    daily=np.zeros((db.days,9))
    known=np.isfinite(x.net)
    y=np.where(known,x.net,0.).reshape(-1,10)
    index=db.t[key[::10]]
    overlap=np.asarray([len(set(row)&set(top[t]))for row,t in zip(key.reshape(-1,10),index)])
    first=np.asarray([row[0]==top[t][0]for row,t in zip(key.reshape(-1,10),index)])
    daily[index]=np.column_stack([np.ones(len(index)),overlap,first,np.sum(x.fill.reshape(-1,10),axis=1),
        np.sum(known.reshape(-1,10),axis=1),np.sum((x.fill&known).reshape(-1,10),axis=1),
        np.sum(y>0,axis=1),100*y.sum(axis=1),np.sum(x.broken.reshape(-1,10),axis=1)])
    return daily


def offers(d,spans):
    names=list(d)
    assert names[0]=='B'
    for p,(a,b) in spans.items():
        for entry in ENTRIES:
            tables=[r[entry][a:b-HOLD+1]for r in d.values()]
            common=np.array([z[:,4]==10 for z in tables]).all(axis=0)
            diff=[]
            for key,x in zip(names,tables,strict=True):
                days,overlap,first,fill,n,filled,win,total,brk=x.sum(axis=0)
                assert days>0 and n>0 and filled>0
                use=common*x[:,7]/10
                diff.append(use)
                emit('rsObjectiveOffer',period=p,mode=key,entry=entry,days=days,n=10*days,
                    overlap=10*overlap/days,first=100*first/days,fill=fill,known=n,matureFills=filled,
                    win=100*win/filled,avg=total/filled,ev=total/n,broke=brk,paired=common.sum(),
                    equal=use.sum()/common.sum())
            if len(tables[0])<60:continue
            for k,r in zip(names[1:],spread(np.column_stack(diff),common.astype(float),60,REPS)):
                # spread estimates B minus alternative. Align with the cash convention.
                emit('rsObjectiveMean',period=p,entry=entry,mode=k,control='B',diff=-r['estimate'],
                    interval=-np.asarray(r['raw'])[::-1],simultaneous=-np.asarray(r['simultaneous'])[::-1],
                    block=60,reps=r['reps'],pairs=r['pairs'])


def cash(db,src,arm,entry,p,span,case,mode):
    sources=[src,arm] if case=='withR' else [src]
    r=simulate(db,sources,span,participation=capacity(5 if case=='limited'else 0))
    assert not r.checks['unresolved'] and r.checks['minCash']>-.01
    m=r.metrics()
    emit('rsObjectiveCash',period=p,mode=mode,entry=entry,case=case,
        r2=sum(not db.allowed[db.t[q.ix]] for q in r.trades),
        **{f:m[f]for f in STAT})
    return r


def contrast(bank,keys):
    for (entry,case,p),rows in bank.items():
        assert list(rows)==keys
        x=np.column_stack([np.diff(np.log(r.nav[1:]))for r in rows.values()])
        if not (case=='normal' or p in ('all','main','recent')):continue
        pairs=[(k,'B') for k in keys[1:]]
        for metric,z in bands(x,keys,pairs,rows['B'].length,60,REPS):
            emit('rsObjectiveCI',period=p,entry=entry,case=case,metric=metric,block=60,**z)


def run(db,seq,box=None):
    spans={p:period(db,ERAS[p])for p in RANGES}
    arms=recovery_arms(db)
    normal=replace(arms['regular'],daily=2)
    d={}
    for g in ('regular','hard'):
        bank={}
        for k,rows in seq.items():
            choices=tables(plan(db,rows,g))
            if g=='regular':
                d[k]={kind:review(db,seq['B'],choices[kind],kind,db.days-1,box)for kind in ENTRIES}
            for entry in ENTRIES:
                for case in BASES:
                    if (g=='hard')!=(case=='adverse'):continue
                    for p,span in spans.items():
                        book=cash(db,choices[entry],normal,entry,p,span,case,k)
                        bank.setdefault((entry,case,p),{})[k]=book
        contrast(bank,list(seq))
    offers(d,spans)
