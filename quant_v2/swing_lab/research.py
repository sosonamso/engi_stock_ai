"""Annual expanding backtests. No information after the prediction day as input."""
import numpy as np

from .network import Network, expected, moments, sample, standardize, SEEDS
from .diagnostics import diagnostics, calendar
from .evaluate import compare, validate_returns, emit, WINDOWS
from .account import BASE


def daily_reorder(db, orders, scores, take=10):
    return [sorted(row, key=lambda j: -scores[j])[:take] for row in orders]


def selected(orders, mask):
    # Filter within the Top 10. No silent replacement by lower-ranked names.
    return [[j for j in row if mask[j]] for row in orders]


def basic(db, ix):
    return db.z[ix], None


def context(db, ix):
    # The ATR ratio and absolute market trend are not recoverable from ranks.
    return np.column_stack([db.z[ix], db.breadth[db.t[ix]], np.log(db.x[ix, 32])]).astype('f4'), None


def fit_years(db, configs, epochs=8, start=2014, first=2019, count=96, last=2026, shift=0):
    predictions, seeds = {}, {}
    prior = np.full((db.days, 4), np.nan)
    for year in range(first, last+1):
        train = sample(db, year, start=start, count=count, shift=shift)
        test = np.flatnonzero(db.year[db.t] == year)
        assert db.t[train].max()+20 < db.t[test].min()
        y = db.net[train].astype('f4')
        prior[db.year == year] = moments(y)
        for name, reader, layers, repeats, shuffle in configs:
            x, seq = reader(db, train)
            test_x, test_seq = reader(db, test)
            x, test_x = standardize(x, test_x)
            if seq is not None:
                seq, test_seq = standardize(seq, test_seq)
            target = y
            if shuffle:
                # Same dates, same sizes, same outcomes; shuffle names *within each date*.
                target = np.random.default_rng(778+year).permuted(y.reshape(-1, count), axis=1).ravel()
            p = []
            losses = []
            for seed in SEEDS[:repeats]:
                m = Network(x.shape[1], layers, seed, seq.shape[1:] if seq is not None else None)
                scores = m.fit(x, target, seq, epochs=epochs, lr=.002 if layers else .006)
                losses.append(scores)
                single = m.predict(test_x, test_seq)
                p.append(single)
                if repeats > 1:
                    key = name+str(seed)
                    if key not in seeds:
                        seeds[key] = np.full(db.n, np.nan, 'f4')
                    seeds[key][test] = expected(single)[1]
            if name not in predictions:
                predictions[name] = np.full((db.n, 4), np.nan, 'f4')
            # Average joint payout contributions, then recover the conditional means.
            mix = np.mean(p, axis=0)
            mix[:, 1] = np.mean([a[:, 1]*a[:, 0] for a in p], 0)/np.maximum(mix[:, 0], 1.e-7)
            mix[:, 2] = np.mean([a[:, 2]*(1-a[:, 0]) for a in p], 0)/np.maximum(1-mix[:, 0], 1.e-7)
            predictions[name][test] = mix
            emit('fit', mode=name, year=year, train=len(train), test=len(test),
                 last_maturity=db.dates[db.t[train].max()+20], first=db.dates[db.t[test].min()],
                 params=sum(a.size for a in m.params), losses=losses)
    return predictions, seeds, prior


def compare_models(db, configs, **kw):
    predictions, seeds, prior = fit_years(db, configs, **kw)
    diagnostics(db, predictions, prior, WINDOWS)
    orders = db.top(db.base)
    specs = {'B': (orders, BASE, {})}
    base_z = calendar(db, db.base)
    for name, pred in predictions.items():
        ev, utility = expected(pred)
        p = pred[:, 0]
        specs[name] = (db.top(utility), BASE, {})
        if name != 'perm':
            specs[name+'_prob'] = (db.top(p), BASE, {})
            specs[name+'_ev'] = (db.top(ev), BASE, {})
            specs[name+'_blend'] = (db.top(.8*base_z+.2*calendar(db, utility)), BASE, {})
            specs[name+'_sort'] = (daily_reorder(db, orders, utility), BASE, {})
            specs[name+'_60'] = (selected(orders, p >= .6), BASE, {})
            specs[name+'_pos'] = (selected(orders, ev > 0), BASE, {})
        counts = []
        for w in ['early', 'pre', '2026', 'full', 'main']:
            lo, hi = db.span(*WINDOWS[w])
            for pool, choices in [('B', orders), ('own', specs[name][0])]:
                ix = np.array([i for a in choices[lo:hi+1] for i in a], int)
                ix = ix[np.isfinite(db.net[ix]) & np.isfinite(p[ix])]
                for cut in [0., .5, .55, .6]:
                    group = ix[p[ix] >= cut]
                    if len(group) >= 25:
                        y = db.net[group]
                        counts.append([w, pool, cut, len(y), p[group].mean()*100, (y > 0).mean()*100,
                                       ev[group].mean()*100, y.mean()*100, (y <= -.08).mean()*100])
        emit('cohort', mode=name, counts=counts)
    for name, score in seeds.items():
        specs[name] = (db.top(score), BASE, {})
    compare(db, specs)


def study(db, mode):
    if mode == 'check':
        from .confirm import DECAY
        db.train_b(decay=DECAY)
    elif mode == 'flow':
        db.train_b(decay={'H3': (2011, 3, .03)})
    else:
        db.train_b()
    validate_returns(db, db.top(db.base))
    if mode == 'net':
        compare_models(db, [('linear', basic, (), 1, False),
                            ('dense', basic, (64, 32, 16), 3, False),
                            ('ctx', context, (64, 32, 16), 3, False),
                            ('perm', basic, (64, 32, 16), 1, True)])
    elif mode == 'audit':
        from .audit import audit
        audit(db)
    elif mode == 'chart':
        from .chart import chart_study
        chart_study(db)
    elif mode == 'flow':
        from .flow import flow_study
        flow_study(db)
    elif mode == 'check':
        from .confirm import check_study
        check_study(db)
    else:
        raise ValueError('mode')
