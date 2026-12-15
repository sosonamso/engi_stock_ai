"""Can a second learner pick winners among previously ranked B candidates?

Every model sees the exact same dated shortlists and the same cash constraints.
A fixed top-five filter uses ten account slots and a ten-percent per-order cap.
"""
import numpy as np
from .contest import accounts, quality, paired_intervals
from .network import SEEDS, expected
from .shortlist import KINDS, prepare, train_years, make_tables, calibrate, blend
from .diagnostics import auc, spearman
from .stages import gated, low_atr, execute
from .evaluate import emit, resample, interval
from .vintage import COMPARE


def ranked_rows(table, score, days, n=5, cutoff=None):
    """Sort among B nominations only. Ranking does not look at realized outcomes."""
    orders = [[] for _ in range(days)]
    for t,ids,s in zip(table.t[::10],table.indices.reshape(-1,10),score.reshape(-1,10)):
        j = np.argsort(-s,kind='stable')
        j = j[np.isfinite(s[j])]
        if cutoff is not None:
            j = j[s[j]>=cutoff]
        orders[t] = ids[j[:n]].tolist()
    return orders


def same_n(top, selected):
    return [list(row[:len(mask)]) for row,mask in zip(top,selected)]


def summarize_day(y,s):
    # Drop incomplete days for the descriptive contrast only. Even on these days
    # the actual order list is selected without looking at y.
    if not (np.isfinite(y).all() and np.isfinite(s).all()):
        return np.full(7,np.nan)
    order = np.argsort(-s,kind='stable')
    wins = (y>0).astype(float)
    a,b = order[:5],order[5:]
    return np.array([auc(y,s),spearman(y,s),
                     100*(y[a].mean()-y[b].mean()),100*(wins[a].mean()-wins[b].mean()),
                     100*(y[a].mean()-y[:5].mean()),100*(wins[a].mean()-wins[:5].mean()),
                     100*y[a].mean()])


def date_series(db,table,score):
    m = np.full((db.days,7),np.nan)
    for t,y,p in zip(table.t[::10],table.y.reshape(-1,10),score.reshape(-1,10)):
        m[t] = summarize_day(y,p)
    return m


def stats_by_day(db,table,scores):
    daily = {k:date_series(db,table,z) for k,z in scores.items()}
    for w in ('main','full','early','pre','late','2019','2020','2021','2022','2023','2024','2025','2026'):
        start,end = db.span(*COMPARE[w])
        # Require full observation by the end of the comparison period.
        metrics = {k:v[start:end-20+1] for k,v in daily.items()}
        for k,m in metrics.items():
            emit('inside',period=w,mode=k,n=np.isfinite(m).sum(0),values=np.nanmean(m,0))
        if w not in ('main','full'):
            continue
        for block in (20,60):
            labels,means,draws = [],[],[]
            def add(k,j,name,diff):
                labels.append((k,j,name))
                means.append(np.nanmean(diff))
                with np.errstate(invalid='ignore',divide='ignore'):
                    draws.append(resample(np.nan_to_num(diff),block)/resample(np.isfinite(diff)*1.,block))
            for k,z in metrics.items():
                add(k,'chance','auc',z[:,0]-.5)
                add(k,'rest','return',z[:,2])
                if k!='B':
                    add(k,'B5','return',z[:,4])
                    add(k,'B5','win',z[:,5])
            for k in ('lstm','gru'):
                for metric,j in [('auc',0),('return',4)]:
                    add(k,k+'_scramble',metric,metrics[k][:,j]-metrics[k+'_scramble'][:,j])
            for (k,j,metric),s in zip(labels,paired_intervals(means,draws)):
                emit('pickStats',mode=k,control=j,metric=metric,period=w,block=block,**s)


def randomized(db,top,picks,mode,trials=250):
    """Same day, same number of nominations. Cash or fills may still differ."""
    days = [t for t,row in enumerate(picks) if row]
    fields = ['cagr','dd','win','avg','n','exposure']
    rng = np.random.default_rng(45191)
    scores = {w: [] for w in ('main','full')}
    for trial in range(trials+1):
        orders = picks
        if trial:
            orders = [[] for _ in top]
            order = rng.random((len(days),10)).argsort(1)
            for t,ix in zip(days,order):
                orders[t] = [top[t][j]for j in ix[:len(picks[t])]]
        for w in scores:
            m = execute(db,orders,w).metrics()
            scores[w].append([m[k]for k in fields])
    for w,group in scores.items():
        actual = np.array(group[0])
        random = np.asarray(group[1:])
        good = np.isfinite(random).sum(0)
        counts = (random>=actual).sum(0)
        quantiles = np.nanpercentile(random,[2.5,50,97.5],axis=0)
        emit('sameCount',mode=mode,period=w,trials=trials,fields=fields,actual=actual,
             dist=quantiles,count=good,upper=counts)


def selection(db, table, pred, seeds, prior, top, prefix='', controls=True):
    pred['ensemble'] = blend([pred[k]for k in ('mlp','cnn','lstm','gru')])
    probs = {k:v[:,0] for k,v in pred.items()}
    ordinal = -np.tile(np.arange(10,dtype=float),len(table.t)//10)
    atr = -db.x[table.indices,32].copy()
    ordinal[db.year[table.t]<2019] = np.nan
    atr[db.year[table.t]<2019] = np.nan
    scores = {'B':ordinal,'atr':atr,**probs}
    stats_by_day(db,table,scores)
    accounts(db,'B',top,'stock')
    accounts(db,'B5',ranked_rows(table,ordinal,db.days),'stock',targets=True)
    accounts(db,'atr5',ranked_rows(table,atr,db.days),'stock',targets=True)
    accounts(db,'safe',low_atr(db,top),'stock')
    for name,p in probs.items():
        quality(db,table,name,p,prior,'stock')
        picks = ranked_rows(table,p,db.days)
        accounts(db,name+'_5',picks,'stock',targets=True)
        if 'scramble' in name:
            continue
        high = ranked_rows(table,p,db.days,10,.60)
        count = same_n(top,high)
        accounts(db,name+'_60',high,'stock',targets=True)
        accounts(db,name+'_same',count,'stock')
        accounts(db,name+'_day',gated(top,[bool(a) for a in high]),'stock')
        accounts(db,name+'_8',ranked_rows(table,p,db.days,8),'stock')
        accounts(db,name+'_ev',ranked_rows(table,expected(pred[name])[0],db.days),'stock')
        cp = calibrate(db,table,p)
        quality(db,table,name+'_cal',cp,prior,'stock',since=2022)
        accounts(db,name+'_cal',ranked_rows(table,cp,db.days,10,.60),'stock',since=2022)
        if name in seeds:
            for seed,z in zip(SEEDS,seeds[name]):
                accounts(db,f'{name}_{seed}',ranked_rows(table,z,db.days),'stock',brief=True)
    if controls:
        randomized(db,top,ranked_rows(table,probs['lstm'],db.days),'lstm_5')
        for k in ('lstm','gru','ensemble'):
            random_orders = ranked_rows(table,probs[k],db.days,10,.60)
            randomized(db,top,random_orders,k+'_60')


def hybrid(db):
    top = prepare(db)
    table,_ = make_tables(db,top)
    pred,seeds,prior = train_years(db,table,KINDS+('lstm_scramble','gru_scramble'))
    selection(db,table,pred,seeds,prior,top)
