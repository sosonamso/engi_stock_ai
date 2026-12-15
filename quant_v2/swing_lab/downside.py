"""Use AI as a veto only. Never rerank survivors or replace a dropped name.

Estimate risk on B-only training samples. Keep eight in original B order.
Compare downside separation to normalized ATR on the same fully observed lists.
"""
import numpy as np
from .shortlist import KINDS,prepare,make_tables,train_years,blend
from .contest import accounts,paired_intervals
from .stages import low_atr
from .evaluate import emit,resample
from .data import HOLD
from .diagnostics import auc
from .vintage import COMPARE


def keep(table,risk,days,n=8):
    orders = [[] for _ in range(days)]
    for t,row,p in zip(table.t[::10],table.indices.reshape(-1,10),risk.reshape(-1,10)):
        if not np.isfinite(p).all():
            continue
        take = np.argsort(p,kind='stable')[:n]
        orders[t] = row[np.sort(take)].tolist()
    return orders


def within(y,risk,atr):
    if not (np.isfinite(y).all() and np.isfinite(risk).all()):
        return np.full(7,np.nan)
    event = (y<=-.08).astype(float)
    kept = np.argsort(risk,kind='stable')
    a,b = kept[:8],kept[8:]
    safe = np.argsort(atr,kind='stable')[:8]
    return np.array([auc(event,risk),100*event[a].mean(),100*event[b].mean(),
                     100*y[a].mean(),100*y[b].mean(),100*(y[a]>0).mean(),
                     len(set(safe)&set(a))])


def diagnostics(db,table,scores):
    series = {}
    for name,risk in scores.items():
        a = np.full((db.days,7),np.nan)
        for t,y,p,q in zip(table.t[::10],table.y.reshape(-1,10),risk.reshape(-1,10),
                           scores['atr'].reshape(-1,10)):
            a[t] = within(y,p,q)
        series[name] = a
    for w in ('main','full','early','pre','late'):
        start,end = db.span(*COMPARE[w])
        values = {k:v[start:end+1-HOLD] for k,v in series.items()}
        for name,v in values.items():
            emit('veto',mode=name,period=w,n=np.isfinite(v).sum(0),values=np.nanmean(v,0))
        if w not in ('main','full'):
            continue
        for block in (20,60):
            labels,means,draws = [],[],[]
            for k,v in values.items():
                if k=='atr':
                    continue
                for j,metric in [(0,'auc'),(1,'tail'),(3,'return'),(5,'win')]:
                    d = v[:,j]-values['atr'][:,j]
                    labels.append((k,metric))
                    means.append(np.nanmean(d))
                    with np.errstate(invalid='ignore',divide='ignore'):
                        draws.append(resample(np.nan_to_num(d),block)/resample(np.isfinite(d)*1.,block))
            for (k,metric),r in zip(labels,paired_intervals(means,draws)):
                emit('vetoPair',mode=k,period=w,block=block,metric=metric,**r)


def downside(db):
    top = prepare(db)
    table,_ = make_tables(db,top)
    pred,_,_ = train_years(db,table,KINDS)
    pred['ensemble'] = blend([pred[k] for k in ('mlp','cnn','lstm','gru')])
    scores = {'atr':db.x[table.indices,32].copy()}
    for k,z in pred.items():
        scores[k+'_tail'] = z[:,3]
        scores[k+'_chance'] = 1-z[:,0]
        scores[k+'_loss'] = (1-z[:,0])*z[:,2]
    diagnostics(db,table,scores)
    for name,risk in scores.items():
        orders = keep(table,risk,db.days)
        if name=='atr':
            assert orders==low_atr(db,top)
        accounts(db,name,orders,'veto')
