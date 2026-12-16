"""Distinguish a risk signal from a stop mechanically tied to volatility."""
import copy
import numpy as np
from ..data import training_targets,O,C,L,SEG
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.book import TESTS,Strategy,replay,record
from ..rebuild.settlement import reconcile
from ..rebuild.validation import circular_sum
from ..joint.accounts import effects
from ..evaluate import emit
from .metrics import auc


def plans(db,top):
    low = low_atr(db,top)
    names = {i for t,row in enumerate(top) for i in row if i not in low[t]}
    def size(i):
        return min(.10,.005/db.stops[i])
    equal = {i:v for row in top if row for v in [sum(map(size,row))/len(row)] for i in row}
    return {'B':Strategy(top),'low':Strategy(low),
            'trim':Strategy(top,lambda i:.05 if i in names else .10),
            'budget':Strategy(top,size),'equal':Strategy(top,equal.__getitem__)}


def precost(db,top,a,b):
    """Always compare the exact same nominated names. Stop-independent first
    five days measure underlying risk, whether a position would still be open or not.
    """
    cols = []
    for t in range(a,b+1):
        if t+20 >= db.days or not top[t]:
            continue
        ix = np.array(top[t])
        k = db.sid[ix]
        p = db.tape[db.lut[t,k]]
        future = db.lut[t+1:t+21,k]
        _,fixed = training_targets(future,db.tape,p[:,SEG],p[:,C],np.full(len(ix),.07),db.tax[t+1:t+21])
        raw = db.tape[future[:5]]
        if not (np.isfinite(db.net[ix]).all() and np.isfinite(fixed).all() and
                (raw[:,:,SEG]==p[:,SEG]).all()):
            continue
        risk = db.x[ix,32]
        order = np.argsort(risk,kind='stable')
        fall = raw[:,:,L].min(0)/raw[0,:,O]-1.
        cols.append((t,risk[order],db.net[ix][order],fixed[order],fall[order]))
    return cols


def signal(db,period,span,top):
    a,b = span
    dates,atr,dynamic,fixed,fall = map(np.asarray,zip(*precost(db,top,a,b)))
    for label,r in [('dynamic',dynamic),('fix7',fixed),('drop5',fall)]:
        event = (r<=-.08).astype(float)
        rates = np.column_stack([event[:,:8].mean(1),event[:,8:].mean(1)])
        day = np.zeros((b-a+1,3))
        day[dates-a,0] = 1.
        day[dates-a,1:] = rates
        sample = circular_sum(day,20,6000,199001+a)
        changes = 100*(sample[:,2]-sample[:,1])/np.maximum(sample[:,0],1.)
        emit('sxEqual',period=period,case=label,days=len(dates),auc=auc(event.ravel(),atr.ravel()),
             safe=100*rates[:,0].mean(),hot=100*rates[:,1].mean(),
             gap=100*np.diff(rates.mean(0))[0],ci=np.percentile(changes,[2.5,97.5]),
             keep=100*r[:,:8].mean(),exclude=100*r[:,8:].mean())


def assess(db,top,specs,period,span,case):
    model = copy.copy(db)
    if case=='fix7':
        model.stops = np.full(db.n,.07)
    strategy = {k:v for k,v in specs.items() if case=='dynamic' or k in ('B','low','trim')}
    test = TESTS['strict']
    books = {k:replay(model,s,span,test) for k,s in strategy.items()}
    for k,r in books.items():
        reconcile(model,r,test)
        emit('sxControl',period=period,case=case,mode=k,deep=sum(u.pnl<=-.08 for u in r.trades),
             **record(r))
    contrasts = [('low','B'),('trim','B')]
    if case=='dynamic':
        contrasts += [('budget','B'),('budget','equal')]
    matrix = np.column_stack([np.log1p(r.series()) for r in books.values()])
    for row in effects(matrix,books['B'].length,list(books),contrasts,20,5000):
        emit('sxControlCI',period=period,case=case,**row)
    a,b = span
    # Bootstrap difference in proportions per realized trade. Sample the same
    # calendar blocks in both accounts even when their number of entries differs.
    counter = np.zeros((b-a+1,4))
    for j,k in enumerate(['B','low']):
        for tr in books[k].trades:
            counter[tr.day-a,2*j:2*j+2] += [1,int(tr.pnl<=-.08)]
    sample = circular_sum(counter,20,6000,95607+a)
    delta = 100*(sample[:,3]/np.maximum(1,sample[:,2])-sample[:,1]/np.maximum(1,sample[:,0]))
    emit('sxTailCI',period=period,case=case,counts=counter.sum(0),ci=np.percentile(delta,[2.5,97.5]))
    return books


def size_control(db,top,span,period,books,reps=120):
    a,b = span
    rs = np.random.default_rng(314159)
    active = [t for t in range(a,b) if top[t]]
    values = []
    def summary(r):
        stats = r.metrics()
        return [stats['cagr'],stats['dd'],100*np.mean([u.pnl<=-.08 for u in r.trades])]
    for _ in range(reps):
        ids = np.sort(np.argsort(rs.random((len(active),10)),axis=1)[:,:8],axis=1)
        rows = [[] for _ in top]
        for t,u in zip(active,ids):
            rows[t] = [top[t][j] for j in u]
        values.append(summary(replay(db,Strategy(rows),span,TESTS['strict'])))
    obs = np.asarray(summary(books['low']))
    v = np.asarray(values)
    emit('sxRandom',period=period,reps=reps,obs=obs,q=np.percentile(v,[5,50,95],axis=0),
         better=[(v[:,0]>=obs[0]).sum(),(v[:,1]>=obs[1]).sum(),(v[:,2]<=obs[2]).sum()])


def study(db):
    top = prepare(db)
    specs = plans(db,top)
    for key,year in [('long',2016),('whole',2019),('recent',2022),('test',2024)]:
        span = db.span(year,2026)
        signal(db,key,span,top)
        actual = assess(db,top,specs,key,span,'dynamic')
        assess(db,top,specs,key,span,'fix7')
        if key in ('whole','test'):
            size_control(db,top,span,key,actual)
