"""Fixed four-way deployment checks, reusing the fitted controls.

Does an account started in a different month reach the same conclusion?
No new predictors, parameter selection, private names or individual trades.
Compare each horizon from cash, independently. Adjacent windows overlap.
"""
import numpy as np

import four
from .account import simulate
from .evaluate import emit
from .network import expected
from .stages import gated


def windows(dates, months, *, first='201901', through='202611'):
    """Whole calendar months only. First signal may be taken on day 1 at the close."""
    starts = {}
    ends = {}
    for i,date in enumerate(dates):
        month = date[:6]
        if first <= month <= through:
            starts.setdefault(month,i)
            ends[month] = i
    keys = list(starts)
    ids = np.asarray([int(v[:4])*12+int(v[4:6]) for v in keys])
    if not keys or keys[0]!=first or keys[-1]!=through or np.any(np.diff(ids)!=1):
        raise ValueError('calendar holes')
    if months<1 or months>len(keys):
        raise ValueError('horizon')
    return [(starts[keys[t]],ends[keys[t+months-1]]) for t in range(len(keys)-months+1)]


def stats(values, base):
    """Total return, drawdown, trades and invested fraction. Include empty accounts."""
    total, dd, n, exposure = values.T
    delta = total-base[:,0]
    change = dd-base[:,1]
    flat = np.isclose(delta,0,atol=1.e-8,rtol=0)
    cushion = change>1.e-8
    nonnegative = total>1.e-8
    return dict(count=len(total), positive=nonnegative.sum(), idle=(n==0).sum(),
        returns=np.percentile(total,[0,10,25,50,75,90,100]), worstDD=dd.min(),
        medianDD=np.median(dd), dd10=(dd<=-10).sum(), dd15=(dd<=-15).sum(), dd20=(dd<=-20).sum(),
        above=((delta>0)&~flat).sum(), tied=flat.sum(), smallerDD=cushion.sum(),
        both=((delta>0)&~flat&cushion).sum(), betterInLosses=((base[:,0]<0)&(delta>1.e-8)).sum(),
        baseLosses=(base[:,0]<0).sum(), medianDiff=np.median(delta),
        medianCushion=np.median(change), trades=np.median(n), exposure=np.mean(exposure))


def replay_forward(db,top,methods,proba,edge,years):
    """Compare the actual daily lock, fills and NAV against the independent lab.

    The lab force-sells on its final date. That end-of-study convention has
    no analogue in a running paper account, so verify all earlier dates.
    """
    a,z = db.span(*years)
    refs = {k:simulate(db,orders,years,unit=unit) for k,(orders,unit) in methods.items()}
    book = four.new()
    max_error = 0.
    points = 0
    def code(alias):
        return f'{alias:06d}'
    for t in range(a,z):
        universe = {int(l['code']) for acc in book['accounts'].values() for l in acc['lots']}
        if t>a:
            s = t-1
            row = np.asarray(top[s],int)
            items,high,plans = [],[],{}
            if len(row):
                ids = db.sid[row]
                universe.update(ids)
                codes = [code(i) for i in ids]
                items = [dict(code=c,name=c,market='KOSPI',stop=float(db.stops[j]),
                              segment=int(db.tape[db.lut[s,i],0]),adjClose=float(db.tape[db.lut[s,i],2]))
                         for c,j,i in zip(codes,row,ids)]
                pred = edge[s]
                scores = dict(mlp=proba['mlp'][s],lstm=proba['lstm'][s],
                              ev=expected(pred)[0],upside=pred[:,0]*pred[:,1],
                              downside=(1-pred[:,0])*pred[:,2])
                high,plans = four.choose(codes,db.x[row,32].tolist(),scores,True)
                for k,(orders,_) in methods.items():
                    if plans[k]!=[code(db.sid[i]) for i in orders[s]]:
                        raise ValueError('daily ticket parity')
            elif any(len(orders[s]) for orders,_ in methods.values()):
                raise ValueError('B veto')
            book['next'] = dict(date=db.dates[s],entry=db.dates[t],stamp=db.dates[s]+'200000',
                                allow=bool(len(row)),timely=True,primary=items,high=high,plans=plans)
        prices = {}
        for i in universe:
            bar = db.tape[db.lut[t,i]]
            if bar[0]:
                prices[(0,code(i).encode())] = (int(bar[0]), *map(float,bar[1:6]))
        four.settle(book,db.dates[t],prices)
        for k,ref in refs.items():
            error=abs(book['accounts'][k]['nav']-ref.nav[t-a+1])
            max_error=max(max_error,error)
            points+=1
    if max_error>.01:
        raise ValueError('paper/lab valuation disagreement')
    for k,ref in refs.items():
        if book['accounts'][k]['bought']!=sum(tr.day<z for tr in ref.trades):
            raise ValueError('paper/lab fills')
        m=ref.metrics()
        emit('fourBaseline',mode=k,first=db.dates[a],last=db.dates[z],n=m['n'],dd=m['dd'],
             cagr=m['cagr'],total=m['total'],win=m['win'],avg=m['avg'])
    emit('fourParity',first=db.dates[a],last=db.dates[z-1],sessionCount=z-a,
         observations=points,maxWon=max_error)


def compare_windows(db,top,safe,high,masks,table,market,edge,ranks):
    methods = dict(base=(top,None),trim=(top,lambda i:.05 if high[i] else .10),
                   mlp=(gated(safe,masks[:,0]),None),lstm=(gated(safe,masks[:,1]),None),
                   edge=(ranks,None))
    days=table.t[::10]
    proba={k:dict(zip(days,p.reshape(-1,10))) for k,p in market.items()}
    forecast=dict(zip(days,edge.reshape(-1,10,4)))
    for years in [(2019,2026),(2022,2026)]:
        replay_forward(db,top,methods,proba,forecast,years)
    # Horizons chosen for deployment, before viewing the rolling comparisons.
    for months in (1,3,6,12,24):
        spans=windows(db.dates,months)
        results={}
        for key,(orders,unit) in methods.items():
            values=[]
            for a,z in spans:
                result=simulate(db,orders,None,span=(a,z),unit=unit)
                nav=result.nav
                values.append([100*(nav[-1]/nav[0]-1),100*(nav/np.maximum.accumulate(nav)-1).min(),
                               len(result.trades),100*result.exposure.mean()])
            results[key]=np.asarray(values)
        for first in ('201901','202201'):
            keep=np.asarray([db.dates[a][:6]>=first for a,z in spans])
            for key,data in results.items():
                emit('fourWindow',mode=key,months=months,first=first,lastStart=db.dates[spans[-1][0]][:6],
                     through='202611',**stats(data[keep],results['base'][keep]))
