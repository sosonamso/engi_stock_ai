"""Paired out-of-year diagnostics on eligible buy dates. No ticker results."""
import numpy as np

from .network import expected
from .evaluate import emit, resample, interval


def ranks(x):
    order = np.argsort(x, kind='stable')
    a = x[order]
    i = np.arange(len(a))
    change = a[:-1] != a[1:]
    lo = np.maximum.accumulate(np.where(np.r_[True, change], i, 0))
    hi = np.minimum.accumulate(np.where(np.r_[change, True], i, len(i))[::-1])[::-1]
    result = np.empty(len(x), float)
    result[order] = (lo+hi+1)*.5
    return result


def auc(y, p):
    win = y > 0
    n = win.sum()
    if n == 0 or n == len(y):
        return np.nan
    return (ranks(p)[win].sum()-n*n/2)/(n*(len(y)-n))


def spearman(y, score):
    a, b = ranks(y), ranks(score)
    a -= a.mean()
    b -= b.mean()
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return a@b/norm if norm > 0 else 0.


def calendar(db, scores, pct=False, first=2019):
    result = np.full(db.n, np.nan, 'f4')
    for t in np.flatnonzero((db.year >= first) & db.allowed):
        sl = db.sl(t)
        x = scores[sl]
        if not np.isfinite(x).all():
            continue
        result[sl] = ranks(x)/len(x) if pct else np.clip((x-x.mean())/(x.std()+1e-12), -5., 5.)
    return result


def summarize(x):
    y = np.where(np.isfinite(x), x, 0.)
    count = np.isfinite(x)*1.
    with np.errstate(divide='ignore', invalid='ignore'):
        return [y.sum()/count.sum(), *interval(resample(y)/resample(count))]


def diagnostics(db, predictions, prior, periods):
    # Compare all names on a date with each other, then average the days.
    baseline = np.full((db.days, 2), np.nan)
    linear = np.full((db.days, 4), np.nan)
    for name, prediction in predictions.items():
        ev, utility = expected(prediction)
        by_day = np.full((db.days, 12), np.nan)
        for t in np.flatnonzero(db.allowed & (db.year >= 2019)):
            sl = db.sl(t)
            y = db.net[sl]
            select = np.isfinite(y)
            if select.sum() < 10 or not np.isfinite(prediction[sl]).all():
                continue
            y = y[select]
            up, risk = y > 0, y <= -.08
            p, g, l, q = prediction[sl][select].T.astype(float)
            e, u = ev[sl][select], utility[sl][select]
            if not np.isfinite(baseline[t, 0]):
                b = db.base[sl][select]
                baseline[t] = spearman(y, b), auc(y, b)
            ic = spearman(y, u)
            a = auc(y, p)
            bs = ((p-up)**2).mean()
            base_bs = ((prior[t, 0]-up)**2).mean()
            mse = ((e-y)**2).mean()
            if name.startswith('linear'):
                linear[t] = bs, a, ic, mse
            by_day[t] = (ic, a, bs, base_bs-bs, linear[t, 0]-bs, a-linear[t, 1],
                         ic-linear[t, 2], mse, linear[t, 3]-mse, auc(risk.astype(float), q),
                         ic-baseline[t, 0], a-baseline[t, 1])
        for period, (lo, hi) in periods.items():
            t0, t1 = db.span(lo, hi)
            sl = slice(t0, t1+1)
            if not np.isfinite(by_day[sl, 0]).any():
                continue
            ndays = int(np.isfinite(by_day[sl, 0]).sum())
            metrics = dict(zip('ic auc brier priorGain linearGain aucGain icGain mse mseGain tailAuc vsBic vsBauc'.split(),
                               [summarize(a) for a in by_day[sl].T]))
            emit('diag', mode=name, period=period, n=ndays, **metrics,
                 B_ic=summarize(baseline[sl, 0]), B_auc=summarize(baseline[sl, 1]))
            if period not in ('main', 'full', 'late', 'pre', '2026'):
                continue
            ok = np.flatnonzero(np.isfinite(db.net) & db.allowed[db.t] & (db.t >= t0) &
                                (db.t <= t1) & np.isfinite(prediction[:, 0]))
            for label, code in [('pred', np.searchsorted([.35, .4, .45, .5, .55, .6, .65], prediction[ok, 0], side='right')),
                                ('ev', np.floor(ranks(ev[ok])*10/len(ok)).astype(int))]:
                data = []
                for j in np.unique(code):
                    ix = ok[code == j]
                    if len(ix) < 30:
                        continue
                    y = db.net[ix]
                    data.append([j, len(ix), np.unique(db.t[ix]).size, prediction[ix, 0].mean()*100,
                                 (y > 0).mean()*100, ev[ix].mean()*100, y.mean()*100,
                                 (y <= -.08).mean()*100])
                emit('bins', period=period, mode=name, by=label, bins=data)
