"""Separate ranking, number of positions, and position size.

Candidates were identified in earlier runs. No new return thresholds.
The missing-order stress is a sensitivity check, not a model of broker fills.
"""
import numpy as np

from .account import BASE, Costs, simulate
from .evaluate import compare, emit, uncertainty, validate_returns, WINDOWS
from .vintage import DECAY, COMPARE


def limit(orders, n, cap=None):
    return ([row[:n] for row in orders], BASE, dict(slots=n, unit=cap))


def trained_selection(db, menus):
    """At each year opening, choose from 6 rankers by prior 3-year Sharpe.
    Fixed six slots, keep any pre-existing positions until ordinary exit.
    """
    orders = [()] * db.days
    for year in range(2019, 2027):
        prior = (year-3, year-1)
        first, last = db.span(year, year)
        assert db.span(*prior)[1] < first
        scores = {k: simulate(db, spec[0], prior, **spec[2]).metrics()['sharpe']
                  for k, spec in menus.items()}
        best = max(scores, key=scores.get)
        orders[first:last+1] = menus[best][0][first:last+1]
        emit('selection', year=year, through=year-1, picked=best, past=scores)
    return orders, BASE, dict(slots=6)


def miss(spec, allowed):
    rows, rule, kw = spec
    return [[k for k in r if allowed[k]] for r in rows], rule, kw


def missing_orders(db, specs, trials=120):
    """Paired 10% missing stock-day signals before ordering. No backfill."""
    rng = np.random.default_rng(217167)
    fields = ['cagr', 'dd', 'win', 'avg', 'exposure', 'n']
    values = {k: [] for k in specs}
    for _ in range(trials):
        keep = rng.random(db.n, dtype='f4') >= .10
        for k, spec in specs.items():
            orders, _, kw = miss(spec, keep)
            m = simulate(db, orders, COMPARE['long'], **kw).metrics()
            values[k].append([m[f] for f in fields])
    for name, vals in values.items():
        a = np.array(vals)
        d = a-np.array(values['B'])
        emit('miss', period='long', mode=name, trials=trials, fields=fields,
             dist=np.percentile(a, [5, 50, 95], 0), better=(d[:, 0] > 0).sum(),
             safer=(d[:, 1] > 0).sum(), both=((d[:, 0] > 0) & (d[:, 1] > 0)).sum(),
             delta=np.percentile(d[:, 0], [5, 50, 95]))


def capacity(db):
    db.train_b(decay=DECAY, first=2016)
    orders = {k: db.top(s) for k, s in db.windows.items()}
    smooth = db.top(sum(db.windows[k] for k in DECAY)/len(DECAY))
    validate_returns(db, orders['B'])
    specs = {'B': limit(orders['B'], 10)}
    for n, flag, rows in [(5, 'B_5', orders['B']), (6, 'B_6', orders['B']),
                          (5, 'H2.5_5', orders['H2.5']), (6, 'mean6', smooth)]:
        specs[flag] = limit(rows, n)
        specs[flag+'_cap'] = limit(rows, n, .10)
    specs['mean10'] = limit(smooth, 10)
    specs['H2.5'] = limit(orders['H2.5'], 10)
    # This reference excludes two names each day but can hold ten at once.
    specs['atr8'] = ([[j for j in row if j in sorted(row, key=lambda x: db.x[x, 32])[:8]]
                      for row in orders['B']], BASE, dict(slots=10))
    compare(db, specs, windows=COMPARE)
    choose = {k: limit(rows, 6) for k, rows in orders.items()}
    rolling = trained_selection(db, choose)
    compare(db, {'B': specs['B'], 'past6': rolling}, windows=WINDOWS)
    comparisons = [('H2.5_5', 'B_5'), ('mean6', 'B_6'), ('H2.5_5_cap', 'B_5_cap'),
                   ('mean6_cap', 'B_6_cap'), ('H2.5', 'B'), ('mean10', 'B'),
                   ('H2.5_5', 'H2.5_5_cap'), ('mean6', 'mean6_cap'),
                   ('B_5','B'), ('B_6','B'), ('atr8','B')]
    for w in ['long', 'prior', 'early','pre', 'full', 'main']:
        pool = specs.copy()
        pairs = comparisons.copy()
        if w not in ('long', 'prior'):
            pool['past6'] = rolling
            pairs.extend([('past6','B_6'), ('past6','mean6')])
        for variant, costs in [('std', Costs()), ('hard', Costs(slip=.002, through=.002, cut=1., lag=2))]:
            replays = {k: simulate(db, r, COMPARE[w], costs=costs, **kw) for k, (r, _, kw) in pool.items()}
            metrics = {k: v.metrics() for k,v in replays.items()}
            for a, b in pairs:
                ci = uncertainty({a: replays[a]}, replays[b], 20)[a]
                sa, sb = metrics[a], metrics[b]
                emit('paired', mode=a, reference=b, test=variant, period=w,
                     cagr=sa['cagr'], refCagr=sb['cagr'], dd=sa['dd'], refDD=sb['dd'],
                     exposure=sa['exposure'], refExposure=sb['exposure'],
                     delta=ci['delta'], ci=ci['ci'], minus2=ci['minus2'])
            if variant == 'std':
                for k, r in replays.items():
                    ids = np.array([db.sid[t.ix] for t in r.trades])
                    pnl = np.array([t.pnl for t in r.trades])
                    profit = np.bincount(ids, weights=np.maximum(pnl, 0))
                    best = np.argsort(profit)[-5:]
                    use = ~np.isin(ids, best)
                    daily = np.log1p(r.series())
                    y = db.year[r.t0:r.last+1]
                    annual = [daily[y == yr].sum() for yr in np.unique(y)]
                    emit('dependence', mode=k, period=w, symbols=len(np.unique(ids)),
                         topShare=100*profit[best].sum()/profit.sum(), ev=100*pnl.mean(),
                         restEV=100*pnl[use].mean(), restN=use.sum(),
                         pctYear=100*max(annual)/sum(annual) if sum(annual)>0 else None,
                         minusYear=100*np.expm1(sum(annual)-max(annual)),
                         years=len(annual), positive=sum(x > 0 for x in annual))
    missing_orders(db, {k: specs[k] for k in ['B', 'B_5', 'B_6', 'H2.5_5', 'mean6', 'atr8']})
