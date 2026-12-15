"""Separate architecture, task and training universe.

Replay the original maximum-probability timing rule on the B Top 10. Compare
a whole-market draw and two equally sized samples from identical past dates.
Only aggregated diagnostics and accounts are emitted. Test-time inference is
restricted to B stocks even for models fitted on the wider market.
"""
import numpy as np
from .account import BASE
from .contest import accounts, quality, paired_intervals
from .data import HOLD
from .diagnostics import auc, spearman
from .evaluate import emit, resample, interval
from .hybrid import ranked_rows, same_n, date_series
from .network import SEEDS, sample, Network, standardize
from .paired import charts
from .recurrent import Recurrent
from .research import context
from .shortlist import prepare, make_tables, blend
from .stages import low_atr, gated, describe, execute
from .vintage import COMPARE


def comparison_pool(db, top, seed=9413):
    """One non-B training observation per executable B observation, same day."""
    b_rows, peers = [], []
    rng = np.random.default_rng(seed)
    for t,row in enumerate(top):
        if not row or t+HOLD>=db.days:
            continue
        take = np.asarray(row)
        keep = take[np.isfinite(db.net[take])]
        pool = np.arange(db.ptr[t],db.ptr[t+1])
        pool = pool[np.isfinite(db.net[pool])&~np.isin(pool,take)]
        assert len(pool)>=len(keep)
        b_rows.extend(keep)
        peers.extend(rng.choice(pool,len(keep),replace=False))
    b_rows,peers = np.array(b_rows,int),np.array(peers,int)
    assert np.array_equal(db.t[b_rows],db.t[peers]) and not np.intersect1d(b_rows,peers).size
    return {'only':b_rows,'other':peers}


def model_for(kind,seed):
    hidden = (64,32,16)
    if kind in ('gru','lstm'):
        return Recurrent(53,hidden,seed,(12,6),kind=kind,width=12,dtype=np.float32)
    assert kind in ('mlp','cnn')
    return Network(53,hidden,seed,None if kind=='mlp' else (12,6))


def inputs(db, train, test, kind,order=None):
    x = context(db,train)[0]
    z = context(db,test)[0]
    x,z = standardize(x,z)
    if kind=='mlp':
        return x,z,None,None
    a,b = standardize(charts(db,train,False,order),charts(db,test,False,order))
    return x,z,a,b


def train_universe(db,table,kind,pool,source,first=2019,*,initial=SEEDS,order=None,tag=None):
    """Same optimizer, precision, and evaluation dates for the two small pools."""
    p = np.full_like(table.y,np.nan)
    prior = p.copy()
    seeds = np.tile(p,(len(initial),1))
    for yr in range(first,2027):
        signal = np.flatnonzero(db.year[table.t]==yr)
        test = table.indices[signal]
        boundary = np.flatnonzero(db.year==yr)[0]
        if source=='market':
            train = sample(db,yr)
        else:
            train = pool[source][db.t[pool[source]]+HOLD<boundary]
        assert max(db.t[train])+HOLD < boundary <= min(db.t[test])
        assert np.isfinite(db.net[train]).all()
        x,z,a,b = inputs(db,train,test,kind,order)
        y = db.net[train].astype('f4')
        losses = []
        for j,seed in enumerate(initial):
            m = model_for(kind,seed)
            losses.append(m.fit(x,y,a,epochs=8,batch=1024 if source=='market' else 384))
            seeds[j,signal] = m.predict(z,b)[:,0]
        p[signal] = np.mean(seeds[:,signal].astype('f4'),axis=0)
        prior[signal] = (y>0).mean()
        emit('learn',task=tag or source,mode=kind,year=yr,n=len(train),days=np.unique(db.t[train]).size,
             last=db.dates[db.t[train].max()+HOLD],first=db.dates[db.t[test].min()],predicted=len(test),
             dims=x.shape[1],channels=0 if a is None else a.shape[-1],
             params=sum(v.size for v in m.params),seeds=list(initial),loss=losses)
    return p,prior,seeds


def report(db,top,table,daily,kind,source,p,prior,seeds):
    quality(db,table,kind,p,prior,source)
    per_day = date_series(db,table,p)
    max_p = np.max(p.reshape(-1,10),axis=1)
    mask = np.zeros(db.days,bool)
    mask[daily.t] = max_p>=.60
    safe = low_atr(db,top)
    day = gated(safe,mask)
    high = ranked_rows(table,p,db.days,10,.60)
    for suffix,orders in [('date',day),('5',ranked_rows(table,p,db.days)),
                          ('60',high),('same',same_n(top,high))]:
        accounts(db,kind+'_'+suffix,orders,source,targets=suffix=='date')
    if source=='market':
        for label,r in [('date',day),('5',ranked_rows(table,p,db.days)),('60',high)]:
            result = execute(db,r,'long')
            emit('result',task=source,mode=kind+'_'+label,period='long',test='std',exitRule='all15',
                 signalDays=sum(bool(a) for a in r[:-1]),**describe(db,result,True))
    for j,seed in enumerate(SEEDS):
        mask[daily.t] = np.max(seeds[j].reshape(-1,10),axis=1)>=.60
        accounts(db,kind+'_date_'+str(seed),gated(safe,mask),source,brief=True)
    for w in ('full','main','early','pre','late'):
        a,b = db.span(*COMPARE[w])
        sync = per_day[a:b+1-HOLD]
        use = (daily.t>=a)&(daily.t+HOLD<=b)&np.isfinite(daily.y)
        y = daily.y[use]
        emit('scope',task=source,mode=kind,period=w,n=np.isfinite(sync).sum(0),
             cross=np.nanmean(sync,axis=0),dates=len(y),timingAuc=auc(y,max_p[use]),
             timingIC=spearman(y,max_p[use]))
    return per_day


def universe(db,kind):
    top = prepare(db)
    stocks,daily = make_tables(db,top)
    pool = comparison_pool(db,top)
    all_stats = {}
    for source in ('market','only','other'):
        p,prior,seeds = train_universe(db,stocks,kind,pool,source,first=2016 if source=='market' else 2019)
        all_stats[source] = report(db,top,stocks,daily,kind,source,p,prior,seeds)
    for w in ('main','full'):
        a,b = db.span(*COMPARE[w])
        for block in (20,60):
            diffs,means,tags = [],[],[]
            for reference in ('market','other'):
                values = (all_stats['only']-all_stats[reference])[a:b+1-HOLD]
                for col,metric in [(0,'auc'),(2,'spread'),(4,'return'),(5,'win')]:
                    d = values[:,col]
                    tags.append((reference,metric))
                    means.append(np.nanmean(d))
                    with np.errstate(divide='ignore',invalid='ignore'):
                        diffs.append(resample(np.nan_to_num(d),block)/resample(np.isfinite(d)*1.,block))
            for (ref,field),stats in zip(tags,paired_intervals(means,diffs)):
                emit('scopeGap',mode=kind,control=ref,period=w,block=block,field=field,**stats)
