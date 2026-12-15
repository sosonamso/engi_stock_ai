"""Compare groups within the very same signal dates. Never use them to choose orders."""
import numpy as np

from ..data import HOLD
from ..evaluate import emit
from ..overlap import isolated
from ..rebuild.validation import circular_sum
from .accounts import PERIODS, MAIN


def classify(d):
    """Exclusive memberships of two 5-name lists, with and without the ATR screen."""
    b5 = d.base[:5]
    low = set(d.low)
    pick = d.low[:len(d.mix)]
    return {'low':d.low, 'mix':d.mix, 'matched':pick, 'edge':d.edge, 'B5':b5,
            'hot':[j for j in d.base if j not in low],
            'hotEdge':[j for j in d.edge if j not in low],
            'other':[j for j in d.low if j not in d.mix],
            'common':[j for j in b5 if j in d.edge],
            'onlyB':[j for j in b5 if j not in d.edge],
            'onlyEV':[j for j in d.edge if j not in b5],
            'neither':[j for j in d.base[5:] if j not in d.edge],
            'new':[j for j in d.mix if j not in pick],
            'dropped':[j for j in pick if j not in d.mix],
            'firstEV':d.mix[:1], 'firstB':d.low[:1]}


def selections(days, a, z):
    """Use a valid subsequent opening, and separately mark full 20-session coverage."""
    masks = {k:np.zeros(z-a+1, bool) for k in ('both', 'mlp', 'lstm', 'none')}
    for t in range(a, z):
        if days[t] is not None:
            masks[days[t].state][t-a] = True
    both = masks['both']
    def subset(fn):
        return np.array([bool(h and fn(days[a+i])) for i,h in enumerate(both)])
    masks['all'] = np.logical_or.reduce(list(masks.values()))
    masks['isolated'] = isolated(both)
    masks['exact4'] = subset(lambda d: len(d.mix)==4)
    masks['needsHot'] = subset(lambda d: not d.independent)
    masks['lowPass'] = subset(lambda d: d.independent)
    return masks


def avg(values):
    return None if not len(values) else np.mean(values)


def summarize(db, days, ts, name, groups):
    ids = [j for t in ts for j in groups[t][name]]
    count = sum(bool(groups[t][name]) for t in ts)
    if count < 5 or len(ids)<10:
        return dict(days=count, n=len(ids))
    y = db.net[ids]*100
    pred = np.array([days[db.t[j]].ev[j] for j in ids])*100
    assert np.isfinite(y).all() and np.isfinite(pred).all()
    return dict(days=count, n=len(y), names=len(set(db.sid[ids])),
                avg=y.mean(), forecast=pred.mean(), bias=(pred-y).mean(),
                win=100*(y>0).mean(), deep=100*(y<=-8).mean(),
                gain=avg(y[y>0]), loss=avg(-y[y<=0]), med=np.median(y))


def daily_effect(db, ts, groups, x, y, a, z, reps=12000):
    """Equal weight per day. Preserve omissions when drawing calendar blocks."""
    rows = np.zeros((z-a+1, 4))
    for t in ts:
        i,j = groups[t][x],groups[t][y]
        if i and j:
            left, right = db.net[i], db.net[j]
            rows[t-a] = [1, 100*(left.mean()-right.mean()),
                         100*((left>0).mean()-(right>0).mean()),
                         100*((left<=-.08).mean()-(right<=-.08).mean())]
    count = int(rows[:,0].sum())
    if count<5:
        return dict(n=count)
    v = rows[:,1:].sum(0)/count
    out = dict(n=count, diff=v[0], win=v[1], deep=v[2],
               better=int((rows[:,1]>1.e-10).sum()), worse=int((rows[:,1]<-1.e-10).sum()))
    if reps:
        for block in (20,60,120):
            sums = circular_sum(rows, block, reps, 92481+block+len(rows))
            live = sums[sums[:,0]>0]
            draws = live[:,1:] / live[:,:1]
            out['b'+str(block)] = dict(valid=len(draws), ci=np.percentile(draws,[2.5,97.5],axis=0))
    return out


def informative(days, a, sel):
    chosen = [days[a+i] for i in np.flatnonzero(sel)]
    return dict(signals=len(chosen), counts=[sum(len(d.mix)==k for d in chosen) for k in (3,4,5)],
                kept=sum(len(d.mix) for d in chosen),
                needsHot=sum(not d.independent for d in chosen),
                anyDouble=sum(d.same for d in chosen),
                anyLowDouble=sum(bool(d.voted) for d in chosen),
                lowDouble=sum(len(d.voted) for d in chosen),
                mixDouble=sum(len(set(d.mix)&set(d.voted)) for d in chosen),
                mixNegative=sum(d.ev[j]<0 for d in chosen for j in d.mix))


def calibration(db, days, ts, key, w):
    """Fixed point forecast bins. Each record is a nomination, not a fill."""
    labels = ['negative', '0to1', '1to2', '2plus']
    bins = {k:[] for k in labels}
    for t in ts:
        d = days[t]
        for j in (d.base if key=='all' else d.low):
            s = 100*d.ev[j]
            bins[labels[np.searchsorted([0,1,2],s,side='right')]].append([s,db.net[j]*100,t])
    for label, observations in bins.items():
        n = len(observations)
        if n < 10 or len(set(row[2] for row in observations)) < 5:
            continue
        pred, actual, stamp = np.array(observations).T
        emit('jBin', period=w, state=key, bucket=label, n=n, days=len(set(stamp)),
             predicted=pred.mean(), actual=actual.mean(), win=100*(actual>0).mean(),
             deep=100*(actual<=-8).mean())


def compare(db, days):
    groups = {i:classify(d) for i,d in enumerate(days) if d is not None}
    for w, years in PERIODS.items():
        a,z = db.span(*years)
        masks = selections(days, a, z)
        for key, sel in masks.items():
            if key not in ('all','both') and w not in MAIN:
                continue
            ts = a+np.flatnonzero(sel)
            mature = ts[ts+HOLD<=z]
            full = [t for t in mature if np.isfinite(db.net[days[t].base]).all()]
            emit('jState', period=w, state=key, eligible=len(ts), mature=len(mature), complete=len(full),
                 **(informative(days,a,sel) if key=='both' else {}))
            if len(full)<5:
                continue
            names = list(groups[full[0]]) if key in ('all','both') and w in MAIN else ['low','mix','matched','other']
            for name in names:
                emit('jCell', period=w, state=key, group=name, **summarize(db, days, full, name, groups))
            if key in ('all','both') and w in MAIN:
                calibration(db, days, full, key, w)
            pairs = [('mix','matched')]
            if w in MAIN and key in ('all','both','exact4','isolated'):
                pairs += [('mix','other'),('new','dropped'),('onlyEV','onlyB'),('firstEV','firstB'),
                          ('edge','B5'),('mix','low'),('low','hot')]
            for x,y in pairs:
                emit('jPair', period=w, state=key, mode=x, control=y,
                     **daily_effect(db,full,groups,x,y,a,z,reps=12000 if w in MAIN else 0))
    print('JOINT_SELECTION_READY', flush=True)
