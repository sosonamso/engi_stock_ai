"""Backward stress from 2016, reusing earlier dates, NOT a virgin holdout.

Run before adding any other grid. The early years were used in setting up
the existing models. The known-answer 2022+ B series must not change.
"""
import numpy as np

from .account import BASE, Costs, simulate
from .evaluate import compare, validate_returns, WINDOWS, emit
from .research import context, fit_years, selected
from .data import solve

DECAY = {f'H{h}': (2011, h, .03) for h in [2, 2.5, 3, 3.5, 4]}
OLDER = {'prior': (2016, 2018), **{str(i): (i, i) for i in range(2016, 2019)}}
COMPARE = {'long': (2016, 2026), **OLDER, **WINDOWS}


def subset(db):
    """Remove the first 10 momentum variables, contrasting re-fit and masking."""
    mask = np.arange(250) % 50 >= 10
    hist = db.train_b(history_only=True)
    refit = np.full(db.n, np.nan)
    omit = refit.copy()
    for yr in range(db.first, 2027):
        terms = [v for (s, m), v in hist.items() if s >= 2014 and m < yr]
        a = solve(sum(z[0][mask][:, mask] for z in terms), sum(z[1][mask] for z in terms))
        # Same trace/parameter-count regularization convention.
        for t in np.flatnonzero(db.year == yr):
            sl = db.sl(t)
            x = db.design(t)[:, mask]
            refit[sl] = x@a
            omit[sl] = x@db.coefficients[yr, 'B'][mask]
    return omit, refit


def vintage(db):
    db.train_b(first=2016, decay=DECAY)
    orders = db.top(db.base)
    validate_returns(db, orders)
    omit, refit = subset(db)
    # Equal score average across neighbouring half-lives; no optimization.
    smooth = sum(db.windows[k] for k in DECAY)/len(DECAY)
    simple = -db.z[:, 32]+db.z[:, 24]-db.z[:, 14]-db.z[:, 25]
    specs = {'B': (orders, BASE, {})}
    for name, score, n in [('B_6', db.base, 6), ('H3', db.windows['H3'], 10),
                           ('H3_6', db.windows['H3'], 6), ('H2.5_6', db.windows['H2.5'], 6),
                           ('H2.5_5', db.windows['H2.5'], 5), ('mean6', smooth, 6),
                           ('mean10', smooth, 10), ('simple', simple, 10), ('lowATR', -db.x[:,32], 10),
                           ('omit_momentum', omit, 10), ('refit', refit, 10)]:
        specs[name] = (db.top(score, n=n), BASE, dict(slots=n))
    opts = []
    for row in orders:
        names = set(sorted(row, key=lambda j: db.x[j, 32])[:8])
        opts.append([j for j in row if j in names])
    specs['atr8'] = (opts, BASE, {})
    specs['H3_cap'] = (specs['H3_6'][0], BASE, dict(slots=6, unit=.1))
    compare(db, specs, windows=COMPARE, stresses=False)
    pred, _, _ = fit_years(db, [('ctx', context, (64, 32, 16), 3, False)], first=2016, last=2018)
    picks = selected(orders, pred['ctx'][:, 0] >= .60)
    same = [row if a else [] for row, a in zip(orders, picks)]
    compare(db, {'B': specs['B'], 'ctx60': (picks, BASE, {}), 'sameDay': (same, BASE, {})},
            windows=OLDER, stresses=False)
    for w in ['prior', 'main', 'full', 'long']:
        for name, (order, rule, kw) in specs.items():
            for method, costs in [('hard', Costs(slip=.002, through=.002, cut=1., lag=2)),
                                  ('slipFill', Costs(slip=.002, through=.002)),
                                  ('delay', Costs(lag=2))]:
                r = simulate(db, order, COMPARE[w], rule, costs, **kw)
                emit('vintage', mode=name, period=w, test=method, **r.metrics())
