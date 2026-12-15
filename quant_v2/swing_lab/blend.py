"""Falsify the exploratory B + 20% relative neural-payout combination.
Same subsamples for linear, B-basis, deep, plus repeats on fresh sample sets.
"""
import numpy as np

from .account import BASE, simulate
from .diagnostics import calendar
from .evaluate import emit, compare, validate_returns, WINDOWS
from .relative import learn
from .vintage import COMPARE
from .confirm import rolling


def blend(db):
    db.train_b(first=2016)
    orders = db.top(db.base)
    validate_returns(db, orders)
    arrays = {}
    for yr in range(2016, 2027):
        for shift in [0, 1001, 2002]:
            test, pred = learn(db, yr, shift=shift, individual=(shift == 0))
            for name, val in pred.items():
                if shift and name != 'crossNN':
                    continue
                key = name if shift == 0 else f'resample{shift}'
                if key not in arrays:
                    arrays[key] = np.full(db.n, np.nan, 'f4')
                arrays[key][test] = val[:, 2]
    arrays['bag'] = (arrays['crossNN']+arrays['resample1001']+arrays['resample2002'])/3
    base = calendar(db, db.base, first=2016)
    specs = {'B': (orders, BASE, {})}
    for name, values in arrays.items():
        z = calendar(db, values, first=2016)
        amounts = [10, 15, 20, 25, 30] if name in ('crossNN', 'bag', 'poly') else [20]
        for amount in amounts:
            weight = amount/100.
            row = db.top((1.-weight)*base+weight*z)
            specs[f'{name}w{amount}'] = (row, BASE, {})
            if name in ('crossNN', 'bag') and amount == 20:
                for n in [6, 8, 9]:
                    opts = []
                    for r in row:
                        keep = set(sorted(r, key=lambda i: db.x[i, 32])[:n])
                        opts.append([i for i in r if i in keep])
                    specs[f'{name}atr{n}'] = (opts, BASE, {})
    m = simulate(db, specs['crossNNw20'][0], WINDOWS['main']).metrics()
    np.testing.assert_allclose([m['total'], m['n']], [200.67, 572], atol=.005)
    compare(db, specs, windows=COMPARE)
    focus = {k: specs[k] for k in ['B', 'crossNNw20', 'polyw20', 'directw20', 'bagw20', 'crossNNatr8']}
    rolling(db, focus, sessions=252)
    rolling(db, focus, sessions=504)
