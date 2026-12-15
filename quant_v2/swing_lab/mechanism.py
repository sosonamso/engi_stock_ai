"""Does downside separation just reproduce the ATR-based stop rule?

Keep the original scores fixed. Re-label the same candidate observations
under a fixed stop and a passive 20-close outcome. Also show upside touches
ignoring the stopping strategy. These are diagnostics, not portfolio returns.
"""
import numpy as np
from .account import Rule
from .choice import sell
from .data import SEG,O,H,HOLD
from .shortlist import prepare,make_tables,train_years
from .contest import paired_intervals
from .evaluate import emit,resample
from .vintage import COMPARE
from .diagnostics import auc


def outcomes(db,table):
    x = {k: np.full_like(table.y,np.nan) for k in ('atrStop','fixed8','noExit','touch15','touch30')}
    for row in np.flatnonzero(np.isfinite(table.y)):
        j = table.indices[row]
        d = db.t[j]
        bars = db.tape[db.lut[d+1:d+1+HOLD,db.sid[j]]]
        if len(bars)!=HOLD or (bars[:,SEG]!=bars[0,SEG]).any():
            continue
        assert bars[0,SEG]>0
        x['atrStop'][row] = table.y[row]
        x['fixed8'][row] = sell(db,j,Rule(stop_factor=.08/db.stops[j])).pnl
        x['noExit'][row] = sell(db,j,Rule(levels=(),stop_factor=2./db.stops[j])).pnl
        peak = bars[:,H].max()/bars[0,O]
        x['touch15'][row] = float(peak>=1.15-1.e-10)
        x['touch30'][row] = float(peak>=1.30-1.e-10)
    return x


def daily(risk,y,event):
    if not (np.isfinite(y).all() and np.isfinite(risk).all()):
        return np.full(5,np.nan)
    pos = y if event else (y<=-.08).astype(float)
    rank = np.argsort(risk,kind='stable')
    a,b = rank[:8],rank[8:]
    return np.array([auc(pos,risk),100*pos[a].mean(),100*pos[b].mean(),
                     100*y[a].mean(),100*y[b].mean()])


def mechanism(db):
    top = prepare(db)
    table,_ = make_tables(db,top)
    labels = outcomes(db,table)
    nets,_,_ = train_years(db,table,('lstm','gru'))
    scores = {'atr':db.x[table.indices,32]}
    scores.update({k:r[:,3] for k,r in nets.items()})
    series = {}
    for method,risk in scores.items():
        for definition,y in labels.items():
            a = np.full((db.days,5),np.nan)
            event = definition.startswith('touch')
            for t,v,p in zip(table.t[::10],y.reshape(-1,10),risk.reshape(-1,10)):
                a[t] = daily(p,v,event)
            series[method,definition] = a
    for w in ('main','full','early','pre'):
        start,end = db.span(*COMPARE[w])
        sample = {k:v[start:end+1-HOLD]for k,v in series.items()}
        for (method,target),v in sample.items():
            emit('mechanism',mode=method,period=w,definition=target,
                 n=np.isfinite(v).sum(0),values=np.nanmean(v,0))
        if w not in ('main','full'):
            continue
        for block in (20,60):
            tags,means,draws = [],[],[]
            for (method,target),v in sample.items():
                checks = [('gap',v[:,2]-v[:,1])]
                if method!='atr':
                    checks.append(('atr',v[:,1]-sample['atr',target][:,1]))
                for test,d in checks:
                    means.append(np.nanmean(d))
                    tags.append((method,target,test))
                    with np.errstate(divide='ignore',invalid='ignore'):
                        draws.append(resample(np.nan_to_num(d),block)/resample(np.isfinite(d)*1.,block))
            for (method,target,test),r in zip(tags,paired_intervals(means,draws)):
                emit('mechanismStats',mode=method,period=w,definition=target,
                     control=test,block=block,**r)
