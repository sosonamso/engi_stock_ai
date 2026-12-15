"""Neighbouring decay/slot settings and attribution of frozen B scores."""
import numpy as np

from .account import BASE, simulate, Costs
from .confirm import rolling
from .evaluate import emit, compare, WINDOWS, uncertainty

DECAY = {f'H{h}': (2011, h, .03) for h in [2, 2.5, 3, 3.5, 4]}
DECAY.update(recent=(2014, 3, .03), softer=(2011, 3, .015), harder=(2011, 3, .06))
GROUPS = ['momentum', 'relative', 'trend', 'volatility', 'volume']


def attribution(db):
    """Partition the additive B score by feature, relative to its same-day mean.
    Removing terms holds fitted weights fixed; this is not a causal estimate.
    """
    drop = np.full((db.n, 5), np.nan, dtype='f4')
    pieces = np.full((db.days, 50, 2), np.nan)
    for t in np.flatnonzero((db.year >= 2019) & db.allowed):
        sl = db.sl(t)
        a = db.design(t)
        coef = db.coefficients[db.year[t], 'B']
        terms = (a*coef).reshape(len(a), 5, 50).sum(1)
        np.testing.assert_allclose(terms.sum(1), db.base[sl], atol=1e-11)
        order = np.lexsort((-db.x[sl, 44], -db.base[sl]))[:10]
        parts = terms.reshape(len(a), 5, 10).sum(2)
        drop[sl] = db.base[sl, None]-parts
        pieces[t, :, 0] = 10000*(terms[order].mean(0)-terms.mean(0))
        pieces[t, :, 1] = 50*(1+db.z[sl][order].mean(0))
    for w, y in WINDOWS.items():
        t0, t1 = db.span(*y)
        p = pieces[t0:t1+1]
        emit('terms', period=w, summary=np.nanmean(p, 0),
             positive=(p[np.isfinite(p[:, 0, 0]), :, 0] > 0).mean(0))
    return {g: db.top(drop[:, i]) for i, g in enumerate(GROUPS)}


def stability(db):
    drops = attribution(db)
    top = {name: db.top(score, 12) for name, score in db.windows.items()}
    specs = {}
    for name, order in top.items():
        for n in (10, 5, 6, 7, 8, 9, 11, 12):
            spec = ([row[:n] for row in order], BASE, dict(slots=n))
            specs[name if n == 10 else name+'_'+str(n)] = spec
    for k, order in drops.items():
        specs['omit_'+k] = (order, BASE, {})
    # Primary fixed candidates existed before these local stability tests.
    windows = {w: WINDOWS[w] for w in ['full', 'main', 'early', 'pre', 'late']}
    compare(db, specs, windows=windows, stresses=False)
    focus = ['B', 'B_6', 'B_7', 'H3', 'H3_6', 'H3_7', 'H3_8', 'H2.5_6', 'H3.5_6']
    rolling(db, {k: specs[k] for k in focus})
    rolling(db, {k: specs[k] for k in focus}, sessions=504)
    for w, years in windows.items():
        results = {k: simulate(db, specs[k][0], years, **specs[k][2]) for k in focus}
        for n in ['_6', '_7', '']:
            ref, alt = results['B'+n], results['H3'+n]
            ci = uncertainty(dict(H3=alt), ref, 20)['H3']
            def entries(r):
                return {(u.day, int(db.sid[u.ix])) for u in r.trades}
            overlap = len(entries(ref) & entries(alt))
            emit('attribution', period=w, slots=int(n[1:]) if n else 10, overlap=overlap,
                 base_n=len(ref.trades), alt_n=len(alt.trades), **ci)
        if w in ('full', 'main'):
            for k, result in results.items():
                a = result.trades
                gain_by_name, gain_by_day = {}, {}
                marks = np.zeros(len(db.dates))
                for trade in a:
                    sid = db.sid[trade.ix]
                    net = trade.proceeds-trade.cost
                    gain_by_name[sid] = gain_by_name.get(sid, 0.)+net
                    gain_by_day[trade.day] = gain_by_day.get(trade.day, 0.)+net
                    marks[trade.day] += 1
                total = result.nav[-1]-result.nav[0]
                emit('concentration', period=w, mode=k, names=len(gain_by_name), dates=len(gain_by_day),
                     best5=100*sum(sorted(gain_by_name.values())[-5:])/total,
                     days5=100*sum(sorted(gain_by_day.values())[-5:])/total,
                     active=100*(marks > 0).sum()/(result.last-result.t0+1),
                     trim5=100*np.mean(np.sort([u.pnl for u in a])[:-5]))
                for label, cost in [('slipFill', Costs(slip=.002, through=.002)),
                                    ('hard', Costs(slip=.002, cut=1., through=.002, lag=2))]:
                    r = simulate(db, specs[k][0], years, costs=cost, **specs[k][2])
                    emit('friction', period=w, mode=k, test=label, **r.metrics())
