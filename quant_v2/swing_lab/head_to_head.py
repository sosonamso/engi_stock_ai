"""Out-of-year calendar comparison prompted by the different 2016 and 2022 results.

Timing only, with identical B eligibility and 8 names. A shuffled temporal
negative control, a matched historical signal budget, unmodified 0.60 cutoffs,
date intersections, and a second disjoint set of parameter initializations.
"""
import numpy as np
from .shortlist import prepare,make_tables
from .universe import train_universe
from .network import SEEDS
from .account import BASE
from .data import HOLD
from .stages import gated,low_atr,execute,describe
from .diagnostics import auc
from .contest import accounts,resampled_auc,paired_intervals
from .evaluate import emit,weights,resample
from .overlap import isolated
from .vintage import COMPARE

FRESH = (1823,3517,9973)


def prior_budget(year,mlp,lstm):
    """Trailing threshold calibrated on earlier score distributions only."""
    mask = np.zeros(len(year),bool)
    for y in np.unique(year[year>=2019]):
        prior = (year<y)&np.isfinite(mlp)&np.isfinite(lstm)
        rate = np.mean(mlp[prior]>=.60)
        threshold = np.quantile(lstm[prior],1.-rate) if rate else np.inf
        mask[year==y] = lstm[year==y]>=threshold
    return mask


def filters(db,t,probs):
    m = {k:(v>=.60) for k,v in probs.items()}
    a,b = m['mlp'],m['lstm']
    m.update(both=a&b,either=a|b,lstmOnly=b&~a,mlpOnly=a&~b,
             budget=prior_budget(db.year[t],probs['mlp'],probs['lstm']))
    result = {}
    for k,z in m.items():
        mask = np.zeros(db.days,bool)
        mask[t] = z
        result[k] = mask
    for k in ['lstm','mlp']:
        result[k+'Solo'] = isolated(result[k])
    return result


def date_analysis(db,daily,probs,task):
    for w in ('long','main','full','early','prior'):
        a,b = db.span(*COMPARE[w])
        valid = (daily.t>=a)&(daily.t+HOLD<=b)&np.isfinite(daily.y)
        t = daily.t[valid]
        y = daily.y[valid]
        p = {k:v[valid] for k,v in probs.items()}
        pairs = [('lstm','mlp')]+([('lstm','scramble')] if 'scramble' in p else [])
        for block in (20,60):
            counts = weights(b-a+1,block)[:,(t-a)//block]
            av = {k:auc(y,v) for k,v in p.items()}
            draws = {k:resampled_auc(y,v,counts) for k,v in p.items()}
            compare = [(k,None) for k in p]+pairs
            centers = [av[k]-(av[j] if j else .5) for k,j in compare]
            diffs = [draws[k]-(draws[j] if j else .5) for k,j in compare]
            for (k,j),r in zip(compare,paired_intervals(centers,diffs)):
                emit('timingPair',task=task,mode=k,control=j or 'chance',period=w,
                     block=block,n=len(y),**r)


def score_account(db,daily,mask,orders,name,task):
    accounts(db,name,orders,task,targets=name in ('lstm','mlp'))
    for w in ('long','prior','2016','2017','2018'):
        if w!='long' and name not in ('mlp','lstm','mlpOnly','lstmOnly','both','scramble'):
            continue
        a,b = db.span(*COMPARE[w])
        for case in (('std','mature','late','cost','hard') if w=='long' and name in ('mlp','lstm') else ['std']):
            r = execute(db,orders,w,case)
            emit('result',task=task,mode=name,period=w,test=case,exitRule='all15',
                 signalDays=int(mask[a:b].sum()),**describe(db,r,w=='long' and case=='std'))
    for w in ('long','prior','main','full','early','pre','late'):
        a,b = db.span(*COMPARE[w])
        valid = (daily.t>=a)&(daily.t+HOLD<=b)&np.isfinite(daily.y)
        keep = mask[daily.t]&valid
        y = daily.y[keep]
        isolated_dates = isolated(mask[a:b+1])
        emit('events',task=task,period=w,mode=name,signals=mask[a:b].sum(),
             nonoverlap=isolated_dates[:-1].sum(),mature=len(y),avg=100*y.mean() if len(y) else None,
             win=100*(y>0).mean() if len(y) else None)


def head_to_head(db,fresh=False):
    task = 'fresh' if fresh else 'comparison'
    top = prepare(db)
    safe = low_atr(db,top)
    stocks,daily = make_tables(db,top)
    probs = {}
    for name in (['mlp','lstm'] if fresh else ['mlp','lstm','scramble']):
        order = None
        if name=='scramble':
            rng = np.random.default_rng(29013)
            order = rng.random((db.n,11)).argsort(1).astype('i1')
        s,_,_ = train_universe(db,stocks,'mlp' if name=='mlp' else 'lstm',None,'market',first=2016,
                                initial=FRESH if fresh else SEEDS,order=order,tag=task+'_'+name)
        probs[name] = s.reshape(-1,10).max(1)
        assert np.isfinite(probs[name]).all()
    date_analysis(db,daily,probs,task)
    for name,mask in filters(db,daily.t,probs).items():
        score_account(db,daily,mask,gated(safe,mask),name,task)
