"""Training sets constructed solely from historically eligible B Top 10 lists.

The eligible list is frozen before reading any future price. A missing outcome
can remove a training label but must never remove a candidate at inference.
"""
from dataclasses import dataclass
import numpy as np

from .data import HOLD
from .paired import charts
from .network import Network, SEEDS, expected, moments
from .recurrent import Recurrent
from .evaluate import emit
from .stages import low_atr
from .calibration import forecast

KINDS = ('linear','mlp','cnn','lstm','gru')
START = 2019


@dataclass
class Table:
    t: np.ndarray
    indices: np.ndarray
    x: np.ndarray
    seq: np.ndarray
    y: np.ndarray
    daily: bool


def make_tables(db, top):
    days = np.array([t for t,row in enumerate(top) if row],int)
    assert db.year[days[0]] == 2016 and all(len(top[t])==10 for t in days)
    idx = np.asarray([top[t] for t in days]).ravel()
    t = np.repeat(days,10)
    assert np.array_equal(db.t[idx], t) and np.all(db.allowed[t])
    # Prior B model was fitted strictly before each signal year, even for
    # the earlier B rankings that serve as labels for the second stage.
    rank = np.tile(np.arange(10),len(days))
    x = np.column_stack([db.z[idx],db.breadth[t],np.log(db.x[idx,32]),
                         db.base[idx],rank/9.])
    bars = charts(db,idx,True).reshape(len(idx),60,6)
    market = db.breadth[t[:,None]+np.arange(-59,1)]
    seq = np.concatenate([bars,market],axis=2)
    assert np.isfinite(x).all() and np.isfinite(seq).all()
    stocks = Table(t,idx,x,seq,db.net[idx],False)
    safe = low_atr(db,top)
    keep = np.array([[j in safe[d] for j in top[d]] for d in days]).ravel()
    subset = lambda v: v[keep].reshape(len(days),8,*v.shape[1:])
    day_x = subset(x).mean(1)
    day_seq = subset(seq).mean(1)
    outcomes = subset(db.net[idx])
    # Strictly require all eight executable labels for training and scoring.
    # Every B-eligible day remains in prediction and account simulation.
    daily = Table(days,subset(idx),day_x,day_seq,outcomes.mean(1),True)
    return stocks,daily


def fold(db, table, year):
    t = table.t
    target = np.flatnonzero(db.year[t]==year)
    first = np.flatnonzero(db.year==year)[0]
    train = np.flatnonzero((t+HOLD < first)&np.isfinite(table.y))
    assert len(target)>0 and len(train)>0 and max(t[train])+HOLD < first <= min(t[target])
    return train,target


def normalize(train, test):
    axes = tuple(range(train.ndim-1))
    mu = train.mean(axes)
    sd = train.std(axes)
    sd[sd<1.e-7] = 1.
    return tuple(np.clip((a-mu)/sd,-5.,5.) for a in (train,test))


def blend(outputs):
    # Mixture of joint moments. Never average conditional payoffs unweighted.
    a = np.asarray(outputs)
    p = a[:,:,0]
    out = a.mean(0)
    out[:,1] = (a[:,:,1]*p).mean(0)/np.maximum(out[:,0],1.e-10)
    out[:,2] = (a[:,:,2]*(1-p)).mean(0)/np.maximum(1-out[:,0],1.e-10)
    return out


def shuffled(sequence):
    # Keep the final five sessions and the observations within each five-session
    # block intact. Change the order of only the previous eleven blocks.
    v = sequence.reshape(len(sequence),12,5,-1).copy()
    order = np.random.default_rng(29013).random((len(sequence),11)).argsort(axis=1)
    v[:,:11] = v[np.arange(len(sequence))[:,None],order]
    return v.reshape(sequence.shape)


def model(kind, seed, dims, shape):
    if kind in ('lstm','gru'):
        return Recurrent(dims,(24,12),seed,shape,kind=kind,width=12)
    assert kind in ('linear','mlp','cnn')
    return Network(dims,() if kind=='linear' else (24,12), seed,
                   shape if kind=='cnn' else None, dtype=np.float64)


def train_years(db, table, kinds=KINDS, seeds=SEEDS, start=START, end=2026,
                epochs=None, prefix='', trace=True):
    out,per_seed = {},{}
    sequence = {}
    for name in kinds:
        if name.endswith('_scramble') and 'shuffled' not in sequence:
            sequence['shuffled'] = shuffled(table.seq)
        out[name] = np.full((len(table.t),4),np.nan)
        per_seed[name] = np.full((len(seeds),len(table.t)),np.nan)
    prior = np.full(len(table.t),np.nan)
    for yr in range(start,end+1):
        train,test = fold(db,table,yr)
        y = table.y[train]
        prior[test] = (y>0).mean()
        a,b = normalize(table.x[train],table.x[test])
        for name in kinds:
            kind = name.split('_')[0]
            path = sequence['shuffled'] if name.endswith('_scramble') else table.seq
            if kind in ('linear','mlp'):
                tr,te = None,None
            else:
                tr,te = normalize(path[train],path[test])
            preds,losses = [],[]
            for i,s in enumerate(seeds):
                m = model(kind,s,a.shape[1],path.shape[1:])
                losses.append(m.fit(a,y,tr,epochs=epochs or (15 if table.daily else 8),
                                    batch=96 if table.daily else 384,
                                    lr=.006 if kind=='linear' else .002))
                pp = m.predict(b,te)
                preds.append(pp)
                per_seed[name][i,test] = pp[:,0]
            out[name][test] = blend(preds)
            if trace:
                emit('learn',task=prefix+('date' if table.daily else 'stock'),mode=name,
                     year=yr,n=len(train),days=np.unique(table.t[train]).size,
                     last=db.dates[table.t[train].max()+HOLD],
                     first=db.dates[table.t[test].min()],predicted=len(test),
                     dims=a.shape[1],channels=0 if tr is None else tr.shape[-1],
                     params=sum(x.size for x in m.params),seeds=list(seeds),loss=losses)
    return out,per_seed,prior


def calibrate(db, table, p, first=2022):
    """Platt scaling using only matured past out-of-year forecasts."""
    result = np.full_like(p,np.nan)
    q = np.clip(p,1.e-6,1-1.e-6)
    logit = np.log(q/(1-q))[:,None]
    for yr in range(first,2027):
        past,now = fold(db,table,yr)
        past = past[np.isfinite(p[past])]
        if not len(past):
            continue
        assert np.isfinite(p[now]).all()
        result[now] = forecast(logit[past],(table.y[past]>0).astype(float),logit[now],True)
    return result


def prepare(db):
    from .stages import execute,check_b
    from .evaluate import validate_returns
    db.train_b(first=2016)
    top = db.top(db.base)
    check_b(execute(db,top,'main'))
    validate_returns(db,top)
    return top
