"""Follow-up to the matched random peer result. Exploratory, no parameter search.

Repeat the peer draw, preserve the signal dates and the training-set size.
Apply a small B-only update after wide training as an alternative to starting
on the restricted sample. Compare all methods ONLY within the same Top 10.
"""
import numpy as np
from .data import HOLD
from .shortlist import prepare, make_tables
from .research import context
from .network import SEEDS, standardize, loss_grad, sample
from .universe import model_for, comparison_pool, train_universe
from .contest import accounts, paired_intervals,resampled_auc
from .hybrid import date_series,ranked_rows
from .evaluate import emit,resample,weights
from .vintage import COMPARE
from .diagnostics import auc
from .stages import low_atr,gated


def adapt(m,x,y,epochs=2,lr=.0002):
    """Continue the same optimizer, retaining the output bias and all weights."""
    for _ in range(epochs):
        order = m.rng.permutation(len(x))
        for i in range(0,len(order),384):
            ix = order[i:i+384]
            z,cache = m.forward(x[ix],training=True)
            m.update(m.backward(cache,loss_grad(z,y[ix])[1]),lr)


def wide(db,table,only):
    baseline,adapted = (np.full_like(table.y,np.nan) for _ in range(2))
    for yr in range(2019,2027):
        first = np.flatnonzero(db.year==yr)[0]
        train = sample(db,yr)
        fine = only[db.t[only]+HOLD<first]
        ix = np.flatnonzero(db.year[table.t]==yr)
        test = table.indices[ix]
        assert max(db.t[np.r_[train,fine]])+HOLD < first <= min(db.t[test])
        raw = context(db,train)[0]
        x,z = standardize(raw,context(db,test)[0])
        _,b = standardize(raw,context(db,fine)[0])
        before,after,loss = [],[],[]
        for seed in SEEDS:
            m = model_for('mlp',seed)
            loss.append(m.fit(x,db.net[train].astype('f4')))
            before.append(m.predict(z)[:,0])
            adapt(m,b,db.net[fine].astype('f4'))
            after.append(m.predict(z)[:,0])
        baseline[ix] = np.mean(before,axis=0)
        adapted[ix] = np.mean(after,axis=0)
        emit('learn',task='adapt',mode='mlp',year=yr,n=len(train),extra=len(fine),
             days=np.unique(db.t[train]).size,last=db.dates[db.t[np.r_[train,fine]].max()+HOLD],
             first=db.dates[db.t[test].min()],predicted=len(test),dims=53,
             channels=0,params=sum(p.size for p in m.params),seeds=list(SEEDS),loss=loss)
    return baseline,adapted


def timing(db,table,probs):
    scores = {k:np.max(v.reshape(-1,10),axis=1) for k,v in probs.items()}
    scores['breadth'] = db.breadth[table.t,0]-db.breadth[table.t,1]
    for w in ('main','full'):
        a,b = db.span(*COMPARE[w])
        mask = (table.t>=a)&(table.t+HOLD<=b)&np.isfinite(table.y)
        y = table.y[mask]
        for block in (20,60):
            counts = weights(b-a+1,block)[:,(table.t[mask]-a)//block]
            av = {k:auc(y,v[mask]) for k,v in scores.items()}
            draws = {k:resampled_auc(y,v[mask],counts) for k,v in scores.items()}
            pairs = [(k,None) for k in scores]+[(k,'market') for k in scores if k!='market']
            stat = [av[k]-(av[j] if j else .5) for k,j in pairs]
            delta = [draws[k]-(draws[j] if j else .5) for k,j in pairs]
            for (k,j),r in zip(pairs,paired_intervals(stat,delta)):
                emit('transferTime',period=w,block=block,n=len(y),mode=k,control=j or 'chance',**r)


def detail(db,table,scores):
    series = {k:date_series(db,table,s) for k,s in scores.items()}
    for w in ('main','full','early','pre','late'):
        a,b = db.span(*COMPARE[w])
        values = {k:v[a:b+1-HOLD] for k,v in series.items()}
        for k,v in values.items():
            emit('transferDay',period=w,mode=k,n=np.isfinite(v).sum(0),values=np.nanmean(v,0))
        if w not in ('main','full'):
            continue
        for block in (20,60):
            contrasts = [('peers','only'),('peers','atr'),('adapt','market'),('adapt','only')]
            tags,estimates,draws = [],[],[]
            for k,j in contrasts:
                for i,metric in ((0,'auc'),(4,'return'),(5,'win')):
                    d = values[k][:,i]-values[j][:,i]
                    tags.append((k,j,metric))
                    estimates.append(np.nanmean(d))
                    with np.errstate(invalid='ignore',divide='ignore'):
                        draws.append(resample(np.nan_to_num(d),block)/resample(np.isfinite(d)*1.,block))
            for (k,j,m),r in zip(tags,paired_intervals(estimates,draws)):
                emit('transferStats',period=w,mode=k,control=j,metric=m,block=block,**r)


def transfer(db):
    top = prepare(db)
    stocks,daily = make_tables(db,top)
    pool = comparison_pool(db,top)
    market,fine = wide(db,stocks,pool['only'])
    only = train_universe(db,stocks,'mlp',pool,'only')[0]
    samples = {}
    for seed in range(9413,9425):
        sample_pool = comparison_pool(db,top,seed)
        key = 'peer'+str(seed)
        assert np.array_equal(sample_pool['only'],pool['only'])
        samples[key] = train_universe(db,stocks,'mlp',{key:sample_pool['other']},key)[0]
    peers = np.mean(list(samples.values()),axis=0)
    core = dict(market=market,adapt=fine,only=only,peers=peers)
    timing(db,daily,core)
    scores = {**core,**samples,'atr':-db.x[stocks.indices,32]}
    detail(db,stocks,scores)
    safe = low_atr(db,top)
    for k,p in scores.items():
        accounts(db,k+'_5',ranked_rows(stocks,p,db.days),'transfer',brief=k in samples)
        if k in core:
            mask = np.zeros(db.days,bool)
            mask[daily.t] = np.max(p.reshape(-1,10),axis=1)>=.60
            accounts(db,k+'_date',gated(safe,mask),'transfer')
            accounts(db,k+'_60',ranked_rows(stocks,p,db.days,10,.60),'transfer')
