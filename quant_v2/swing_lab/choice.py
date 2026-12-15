"""Choose 10 or 13 versus 15 percent at the previous close, before any fill.

The model estimates the increment to realized net P/L, not the next high.
A historical early fill is a condition on training examples only. The entire
shortlist is scored out of year, including rows whose later entry is impossible.
There are no intraday features and no ex-post choice of a profit target.
"""
from dataclasses import replace
import numpy as np
from .account import Lot,STANDARD
from .data import HOLD
from .network import expected
from .shortlist import prepare,make_tables,fold,normalize,train_years
from .stages import execute,describe,STAGES
from .contest import PERIODS,DETAILED,paired_intervals
from .evaluate import emit, resample
from .vintage import COMPARE


def sell(db,ix,rule):
    t = db.t[ix]+1
    assert t+HOLD<=db.days
    bar = db.tape[db.lut[t,db.sid[ix]]]
    lot = Lot(db,ix,t,bar,100,rule,STANDARD)
    for s in range(t,t+HOLD):
        r = lot.update(s,s==t+HOLD-1)
        if r:
            return r
    raise AssertionError('missing closure')


def targets(db,table):
    out = {k:np.full_like(table.y,np.nan) for k in ('all10','all13')}
    for j in np.flatnonzero(np.isfinite(table.y)):
        ix = table.indices[j]
        old = sell(db,ix,STAGES['all15'])
        for k,y in out.items():
            early = sell(db,ix,STAGES[k])
            if early.reason=='target':
                y[j] = early.pnl-old.pnl
            else:
                assert abs(early.pnl-old.pnl)<1.e-10
    return out


def ridge(x,y,test):
    n = len(y)
    tr,te = normalize(x,test)
    co = np.linalg.solve(tr.T@tr+np.eye(x.shape[1])*(.1*n),tr.T@(y-y.mean()))
    return y.mean()+te@co


def forecast(db,table,years=range(2019,2027),trace=True,level=''):
    mu = np.full_like(table.y,np.nan)
    delta = mu.copy()
    for yr in years:
        past,now = fold(db,table,yr)
        y = table.y[past]
        mu[now] = y.mean()
        delta[now] = ridge(table.x[past],y,table.x[now])
        if trace:
            emit('choiceFit',early=level,year=yr,n=len(y),last=db.dates[table.t[past].max()+HOLD],
                 first=db.dates[table.t[now].min()],predicted=len(now),mean=100*y.mean())
    return {'history':mu,'ridge':delta}


def decision(db,table,preds,level):
    policy = np.zeros(db.n,bool)
    policy[table.indices] = preds>0.
    def choose(ix):
        return STAGES[level if policy[ix] else 'all15']
    return choose,policy


def evaluate(db,top,table,policy,choose,method,level):
    for w in PERIODS:
        a,b = db.span(*COMPARE[w])
        valid = (table.t>=a)&(table.t+HOLD<=b)&np.isfinite(table.y)
        s = policy[table.indices]
        chosen = valid&s
        emit('choiceHit',mode=method,early=level,period=w,reached=valid.sum(),
             earlyHits=chosen.sum(),deltaHit=100*table.y[chosen].mean() if chosen.any() else None,
             overall=100*table.y[valid].mean())
        for case in (['std','mature','late','cost','hard'] if w in ('main','full') else ['std']):
            r = execute(db,top,w,case,choose)
            data = describe(db,r,w in DETAILED and case=='std')
            data['firstHit'] = data['target']
            emit('result',task='policy',mode=method,period=w,test=case,exitRule=level,
                 signalDays=sum(bool(row) for row in top[a:b]),earlyChosen=sum(policy[v.ix] for v in r.trades),
                 earlySold=sum(policy[v.ix] and v.reason=='target' for v in r.trades),**data)


def choice(db):
    top = prepare(db)
    stocks,_ = make_tables(db,top)
    changes = targets(db,stocks)
    outputs = {}
    for level,y in changes.items():
        table = replace(stocks,y=y)
        forecasts = forecast(db,table,level=level)
        pred,_,_ = train_years(db,table,('lstm',),prefix=level+'_')
        forecasts['lstm'] = expected(pred['lstm'])[0]
        for k,z in forecasts.items():
            assert np.all(np.isfinite(z[db.year[table.t]>=2019]))
            choose,policy = decision(db,table,z,level)
            evaluate(db,top,table,policy,choose,k,level)
            # All eligible signal days, including unchanged targets, count.
            full = np.where(np.isfinite(stocks.y),np.nan_to_num(y)*(z>0),np.nan)
            joint = full.reshape(-1,10).mean(1)
            daily = np.full(db.days,np.nan)
            daily[table.t[::10]] = 100*joint
            outputs[k,level] = daily
    for w in ('main','full'):
        a,b = db.span(*COMPARE[w])
        for block in (20,60):
            means,draws = [],[]
            for row in outputs.values():
                v = row[a:b-HOLD+1]
                means.append(np.nanmean(v))
                with np.errstate(invalid='ignore',divide='ignore'):
                    draws.append(resample(np.nan_to_num(v),block)/resample(np.isfinite(v)*1.,block))
            for (k,level),r in zip(outputs,paired_intervals(means,draws)):
                emit('choiceStats',mode=k,early=level,period=w,block=block,**r)
