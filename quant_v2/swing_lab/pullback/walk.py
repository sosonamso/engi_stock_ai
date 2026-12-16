"""Walk-forward fitting and conditional probability calibration."""
from dataclasses import dataclass, replace
import numpy as np
from .model import (Bundle, DEEP, CONTROLS, Q, moments, scale, scores, learn,
                    post, calibrate, checked_bytes)
from .events import features, find, confirm
from .outcomes import play, PRIMARY
from ..evaluate import emit

SEEDS = (80309,52723)
P = ('mean',*CONTROLS,*DEEP,'joint')


@dataclass
class Fit:
    e: object
    out: object
    raw: dict
    prob: dict
    limits: np.ndarray
    frozen: np.ndarray
    freeze_limits: np.ndarray
    latest: object
    x: np.ndarray
    seq: np.ndarray
    y: np.ndarray


def labels(db,e,rule=PRIMARY):
    out = play(db,e,rule)
    peak = play(db,e,replace(rule,gain=0.,reclaim=True))
    assert np.array_equal(peak.fill,out.fill)
    y = np.column_stack([out.hit, out.loss, out.net>0., peak.hit]).astype('f4')
    return out, y


def folds(e, eligible, start, end, days):
    # Do not look at a fill, even a failed one, to construct the test population.
    mature = e.t+days < start
    tr = np.flatnonzero(eligible & mature)
    test = np.flatnonzero((e.t >= start) & (e.t <= end))
    assert not len(tr) or e.t[tr].max()+days < start
    return tr, test, mature


def annual(db, e, x, seq, y, out, rule, *, shift=0, seeds=SEEDS, tag='dip',
           controls=True, years=range(2016,2027), final=2024, epochs=6, send=emit):
    """Past pooled forecasts are the only inputs for calibration and cutoffs.
    Use the same trained state in the frozen and expanding tests for year one.
    """
    families = P if controls else ('mean',*DEEP,'joint')
    histories = {k:np.full((len(e),4),np.nan) for k in families}
    probabilities = {k:np.full((len(e),4),np.nan) for k in families}
    limits = np.full((len(e),5),np.nan)
    frozen = np.full((len(e),4),np.nan)
    static = np.full(5,np.nan)
    last = None
    for yr in years:
        start, end = db.span(yr,yr)
        tr, te, past = folds(e,out.fill,start,end,rule.maturity)
        if len(tr)<50 or not len(te):
            raise ValueError('empty training or inference fold')
        norm = moments(x[tr])
        train, test = scale(x[tr],norm), scale(x[te],norm)
        target = y[tr]
        seqtr, seqte = seq[tr], seq[te]
        hist = np.isfinite(histories['joint'][:,0]) & past
        prior = hist & out.fill
        nets = []
        histories['mean'][te] = target.mean(0)
        for s in seeds:
            for j,kind in enumerate(DEEP):
                net = learn(kind,train,seqtr,target,yr*10000+s+shift+j,epochs=epochs)
                nets.append(net)
        for j,k in enumerate(DEEP):
            histories[k][te] = np.mean([scores(m,test,seqte) for m in nets[j::3]],0)
        histories['joint'][te] = np.mean([scores(m,test,seqte) for m in nets],0)
        if controls:
            for kind in CONTROLS:
                histories[kind][te] = np.mean([
                    scores(learn(kind,train,None,target,yr*10000+s+shift,epochs=epochs),
                           test,None) for s in (seeds[:1] if kind=='linear' else seeds)],0)
        for key in families:
            coefficients = post(histories[key][prior],y[prior])
            probabilities[key][te] = (calibrate(histories[key][te],coefficients)
                                       if key != 'mean' else histories[key][te])
        threshold = (np.quantile(histories['joint'][hist,0],Q) if hist.sum()>=50 else np.ones(5))
        limits[te] = threshold
        last = Bundle(int(db.dates[start-1]),norm,seq.shape[1:],nets,
                      post(histories['joint'][prior],y[prior]),threshold)
        if yr == final:
            left = (e.t >= start)
            frozen[left] = last.predict(x[left],seq[left])[0]
            static = calibrate(threshold,last.coef[:,0])
            np.testing.assert_allclose(frozen[te],probabilities['joint'][te],atol=1.e-6)
        send('pbFold',group=tag,year=yr,n=len(tr),ncal=prior.sum(),ntest=len(te),
             lastOutcome=int(db.dates[e.t[tr].max()+rule.maturity]),
             intercept=last.coef[0,0],slope=last.coef[1,0],q=threshold,
             calibratedQ=calibrate(threshold,last.coef[:,0]))
    if last is None:
        raise ValueError('no folds')
    small = te[:100]
    blob, digest = checked_bytes(last,x[small],seq[small])
    send('pbModel',group=tag,through=last.cutoff,bytes=len(blob),digest=digest,
         seeds=len(seeds),width=x.shape[1],seq=seq.shape[1:],checked=len(small))
    return Fit(e,out,histories,probabilities,limits,frozen,static,last,x,seq,y)


def walk(db, tag='dip', rule=PRIMARY, **kw):
    e = find(db)
    if tag == 'confirm':
        e = confirm(db,e)
    out,y = labels(db,e,rule)
    return annual(db,e,*features(db,e),y,out,rule,tag=tag,**kw)
