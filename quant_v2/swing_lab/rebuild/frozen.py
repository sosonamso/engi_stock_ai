"""Frozen before requesting any 2024+ performance for these candidate strategies.

HP is the only primary. Other candidates are diagnostic comparisons; do not
choose an alternative after looking at test performance.
"""
import numpy as np

from ..evaluate import emit
from .book import Strategy,replay,TESTS
from .common import train,top,states,allow
from .discovery import normalize
from .robustness import timed
from .specialist import rankers,models
from .switch import Plan,rank_lists
from .transition import alt_scores

PRIMARY='HP'
# Independent reference runs using only bars and labels available through 2023.
REFERENCE={
    'B':(7.870342,-34.0920469,989),
    'HP':(40.8224033,-20.8439437,1259),
    'DC':(46.427225,-20.4171047,1573),
    'D':(40.71511,-25.6335878,1146),
    'Dual':(38.1817493,-26.8368983,1354),
    'P':(22.7462484,-20.8275395,1107),
    'J':(42.5396494,-31.1852559,1306),
}


def eligibility(st,low=.45,high=.65):
    weak=(st['slow']<low)&(st['delta']>0)
    strong=(st['fast']>=.50)&(st['slow']>high)
    assert not (weak&strong).any()
    return weak,strong


def marks(db,full=True):
    scores=train(db)
    path=alt_scores(db)['P']
    scores['P']=path
    if full:
        y=rankers(db,models(db,False))
        scores['D']=y['special_mean']
        scores['J']=y['special_agree']
        scores['C']=.5*(normalize(db,path)+y['special_center'])
    return scores


def primary(db,lists,st,*,low=.45,high=.65,life=10):
    weak,strong=eligibility(st,low,high)
    rows={'H3':lists['H3'],'hot':allow(lists['P'],strong)}
    policy=timed(db,rows,st,Plan('H3','hot',low=low,sell='none'),life=life)
    assert all(tuple(actual)==tuple(a if cool else b if broad else ())
               for actual,a,b,cool,broad in zip(policy.orders,lists['H3'],lists['P'],weak,strong,strict=True))
    return policy


def portfolios(db,scores,full=True):
    st=states(db)
    ls=rank_lists(db,scores)
    books={'B':Strategy(allow(ls['B'],db.allowed)),PRIMARY:primary(db,ls,st)}
    if full:
        weak,strong=eligibility(st)
        books.update({
            'DC':timed(db,ls,st,Plan('D','C',sell='both')),
            'D':Strategy(allow(ls['D'],weak|strong)),
            'Dual':Strategy(allow(ls['D'],weak|db.allowed)),
            'P':Strategy(allow(ls['P'],db.allowed)),
            'J':Strategy(allow(ls['J'],weak|strong)),
        })
        assert list(books)==list(REFERENCE)
    return st,ls,books


def confirm(db,books):
    for k,v in books.items():
        result=replay(db,v,db.span(2016,2023)).metrics()
        triple=np.array([result['cagr'],result['dd'],result['n']])
        np.testing.assert_allclose(triple,REFERENCE[k],atol=1.e-5,rtol=0)
        emit('fReplica',mode=k,dev=triple)


def accounting(db,st,books):
    from .settlement import reconcile,breakdown
    from .validation import CORE,PERIODS
    weak,strong=eligibility(st)
    for label in CORE:
        span=db.span(*PERIODS[label])
        a,b=span
        emit('fDates',period=label,first=db.dates[a],last=db.dates[b],days=b-a+1,
             weak=weak[a:b].sum(),strong=strong[a:b].sum(),base=db.allowed[a:b].sum(),
             wait=(~(weak|strong))[a:b].sum())
        for test in ['std','strict']:
            for mode in ['B',PRIMARY]:
                r=replay(db,books[mode],span,TESTS[test])
                check=reconcile(db,r,TESTS[test],weak if mode==PRIMARY else None)
                emit('fReconcile',mode=mode,period=label,test=test,**check)
                breakdown(db,r,st,label,mode,test)


def diagnostics(db,st,ls,scores):
    """Single-axis perturbations only. Not candidates or new decision rules."""
    from .validation import CORE,PERIODS
    tests={}
    for k,pair in [('low',(.40,.50)),('high',(.60,.70)),('life',(8,12))]:
        for v in pair:
            tests[k+str(v)]=primary(db,ls,st,**{k:v})
    for level in [5.e9,1.e10]:
        kept={}
        for key in ['H3','P']:
            wide=top(db,scores[key],25)
            kept[key]=[[i for i in day if db.x[i,44]>=np.log1p(level)][:10] for day in wide]
        tests['adv'+str(int(level/1.e8))]=primary(db,kept,st)
    tests['weak']=primary(db,ls,st,high=1.)
    tests['strong']=primary(db,ls,st,low=0.)
    for name,spec in tests.items():
        for label in CORE:
            for mode in ['std','strict']:
                r=replay(db,spec,db.span(*PERIODS[label]),TESTS[mode])
                m=r.metrics()
                emit('fVary',period=label,mode=name,test=mode,
                     **{k:m[k] for k in ['cagr','dd','total','win','avg','exposure','n']})


def study(db):
    from .validation import compare,fresh_starts,simple_controls,placebo
    assert db.dates[-1]=='20261214'
    scores=marks(db)
    st,ls,books=portfolios(db,scores)
    confirm(db,books)
    accounting(db,st,books)
    compare(db,books)
    fresh_starts(db,books)
    simple_controls(db,books,PRIMARY,{k:ls[k] for k in ['B','H3','P','D']})
    diagnostics(db,st,ls,scores)
    placebo(db,books[PRIMARY],trials=180)
