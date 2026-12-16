"""Separate stop geometry in training from live-neutral account simulation."""
from dataclasses import replace
import numpy as np

from ...shortlist import prepare
from ...evaluate import emit
from ..ledger import simulate
from ..statistics import period
from .learn_fits import accumulate,coefficients,cutoff,select
from .learn_compare import BASES,STAT,ERAS,RANGES
from .fittails import profile
from .bridge_labels import CASES,BOOKS,archive
from .bridge_contrasts import resample
from .execution import plan,recovery_arms
from .hold_trials import tables
from .deployment import capacity

REPS=4000


def fit(db,top,y):
    if tuple(y)!=BOOKS:raise ValueError('book order')
    # "Raw" selects the all-days design in the preexisting fit utility.
    training=accumulate(db,{k+'Raw':v for k,v in y.items()},np.zeros(db.days))
    seq={k:[[]for _ in top]for k in y}
    idx=np.arange(250)
    for year in range(2016,int(db.year[-1])+1):
        begin=int(np.searchsorted(db.year,year))
        vectors=[]
        common=None
        for key in y:
            arrays,mp=cutoff(training[key+'Raw'],year)
            last=mp.pop('end')
            assert db.year[last]<year and last<begin
            if key in CASES:
                if common is None:common=(mp,last)
                assert common==(mp,last)
            w=coefficients(idx,arrays)
            if key=='B':assert np.max(np.abs(w-db.coefficients[year,'B']))<1.e-7
            vectors.append(w)
            emit('rsBridgeFit',mode=key,year=year,cutoff=db.dates[last],
                 first=db.dates[begin],features=250,**mp)
        weights=np.column_stack(vectors)
        for t in np.flatnonzero((db.year==year)&db.allowed):
            row=select(db,t,weights)
            if row[0]!=list(top[t]):raise ValueError('original B changed')
            for k,v in zip(seq,row,strict=True):
                assert len(v)==len(set(v))==10
                seq[k][t]=v
    return seq


def compare(db,spans,seq):
    for p,(a,b)in spans.items():
        days=np.flatnonzero(db.allowed[a:b])+a
        # A decision on the very last day is not eligible in this window.
        for k,rr in seq.items():
            chosen=np.array([rr[t]for t in days])
            matched=np.array([len(set(rr[t])&set(seq['B'][t]))for t in days])
            identical=np.array([rr[t][0]==seq['B'][t][0]for t in days])
            atr=db.x[chosen,32].astype(float)
            emit('rsBridgeRank',mode=k,period=p,days=len(days),offers=chosen.size,
                overlap=10.*matched.mean(),first=100.*identical.mean(),
                atr=100.*atr.mean(),atr2=100.*(atr<=.02).mean(),atr6=100.*(atr>=.06).mean())


def accounts(db,seq,addon,spans):
    for tag in ('regular','hard'):
        bank={}
        for key,row in seq.items():
            for e,s in tables(plan(db,row,tag)).items():
                for c in BASES:
                    if (c=='adverse')!=(tag=='hard'):continue
                    for p,span in spans.items():
                        if c in ('withR','adverse')and p not in ('all','main','recent'):continue
                        arms=[s,addon] if c=='withR' else [s]
                        r=simulate(db,arms,span,participation=capacity(5 if c=='limited'else 0))
                        assert not r.checks['unresolved'] and r.checks['minCash']>-.01
                        m=r.metrics()
                        q=dict(mode=key,entry=e,case=c,period=p)
                        emit('rsBridgeCash',**q,
                             r2=sum(not db.allowed[db.t[z.ix]] for z in r.trades),
                             **{k:m[k]for k in STAT})
                        if c in ('normal','limited') and p in ('all','main','recent'):
                            bank.setdefault((e,c,p),{})[key]=r
                            v=profile(db,r)
                            if v:
                                del v['scenarios']
                                emit('rsBridgeTail',**q,**v)
        for (e,c,p),rows in bank.items():
            assert tuple(rows)==BOOKS
            x=np.column_stack([np.diff(np.log(r.nav[1:])) for r in rows.values()])
            for v in resample(x,rows['B'].length,reps=REPS):
                emit('rsBridgeCI',entry=e,case=c,period=p,**v)


def study(db):
    top=prepare(db)
    seq=fit(db,top,archive(db))
    spans={p:period(db,ERAS[p])for p in RANGES}
    addon=replace(recovery_arms(db)['regular'],daily=2)
    compare(db,spans,seq)
    accounts(db,seq,addon,spans)
