"""Can the 0.60 context screen pick stocks, or mostly choose dates?
Secondary tests fixed after the first network run. Not independent holdout data.
"""
import numpy as np

from .account import BASE, simulate
from .diagnostics import summarize, auc
from .evaluate import neural_replication, compare, emit, WINDOWS, aggregate, interval, resample
from .research import fit_years, context, selected


def gate_test(db, p, orders, threshold=.60):
    selected_orders = selected(orders, p >= threshold)
    controls = [a[:len(v)] for a, v in zip(orders, selected_orders)]
    dates_only = [a if v else [] for a, v in zip(orders, selected_orders)]
    daily = np.full((db.days, 8), np.nan)
    for t, (row, picks) in enumerate(zip(orders, selected_orders)):
        if not row:
            continue
        idx = np.asarray(row)
        idx = idx[np.isfinite(db.net[idx])]
        if not len(idx):
            continue
        y = 100*db.net[idx]
        is_hi = p[idx] >= threshold
        daily[t, 0] = y.mean()
        if is_hi.any():
            daily[t, 1] = y.mean()
            daily[t, 2] = y[is_hi].mean()
            daily[t, 3] = is_hi.sum()
            if not is_hi.all():
                daily[t, 4] = y[is_hi].mean()-y[~is_hi].mean()
                daily[t, 5] = 100*((y[is_hi] > 0).mean()-(y[~is_hi] > 0).mean())
        else:
            daily[t, 6] = y.mean()
        daily[t, 7] = auc(y, p[idx])
    for w in ['early', 'main', 'pre', 'full', '2026']:
        first, last = db.span(*WINDOWS[w])
        sl = slice(first, last+1)
        a = daily[sl]
        result = simulate(db, selected_orders, WINDOWS[w])
        values = result.block_stats()
        count = values[:, 0]
        logs = aggregate(100*np.log1p(result.series()), 20)
        eligible = np.isfinite(a[:, 1])
        bdays = np.isfinite(a[:, 0])
        changes = eligible & np.r_[True, ~eligible[:-1]]
        flat = np.concatenate([np.array(row, int) for row in selected_orders[sl]])
        flat = flat[np.isfinite(db.net[flat])]
        delta = interval(safe_mean(a[:, 1])-safe_mean(a[:, 6]))
        emit('timing', period=w, gate=threshold, all_days=bdays.sum(),
             days=eligible.sum(), starts=changes.sum(), both=np.isfinite(a[:, 4]).sum(),
             active=summarize(a[:, 1]), inactive=summarize(a[:, 6]), dayCI=delta,
             pick=summarize(a[:, 2]), stock=summarize(a[:, 4]), stockWin=summarize(a[:, 5]),
             auc=summarize(a[:, 7]), n=len(flat), predicted=100*p[flat].mean(),
             realized=100*(db.net[flat] > 0).mean(), entryDays=(count > 0).sum(),
             effectiveDays=count.sum()**2/max(1, count@count), activeBlocks=(aggregate(count, 20)>0).sum(),
             minus2=100*np.expm1(np.sort(logs)[:-2].sum()/100))
    return selected_orders, controls, dates_only


def safe_mean(x):
    with np.errstate(invalid='ignore', divide='ignore'):
        return resample(np.nan_to_num(x))/resample(np.isfinite(x).astype(float))


def randomize(db, orders, picks, trials=250):
    """Leave signal days, names available, suggestion counts, gate and costs unchanged."""
    rng = np.random.default_rng(2053)
    use = [i for i, row in enumerate(picks) if row]
    for w in ['main', 'full']:
        bench = simulate(db, picks, WINDOWS[w]).metrics()
        fields = ['total', 'dd', 'n', 'win', 'avg', 'gain', 'loss']
        samples = []
        for _ in range(trials):
            choice = [()] * db.days
            for t in use:
                choice[t] = rng.choice(orders[t], size=len(picks[t]), replace=False).tolist()
            m = simulate(db, choice, WINDOWS[w]).metrics()
            samples.append([m[k] for k in fields])
        values = np.array(samples)
        actual = np.array([bench[k] for k in fields])
        emit('random', period=w, trials=trials, fields=fields, actual=actual,
             dist=np.percentile(values, [2.5, 50, 97.5], 0),
             upper=(1+(values >= actual).sum(0))/(trials+1))


def downside(db, orders, pred):
    """Quantify how much of the tail classification is an ATR proxy."""
    p, g, l, q = pred.T
    v = np.full((db.days, 9), np.nan)
    for t in np.flatnonzero(db.allowed & (db.year >= 2019)):
        sl = db.sl(t)
        idx = np.flatnonzero(np.isfinite(db.net[sl]))+sl.start
        if len(idx) < 30:
            continue
        y = (db.net[idx] <= -.08).astype(float)
        atr = db.x[idx, 32]
        v[t, 0], v[t, 1] = auc(y, q[idx]), auc(y, atr)
        v[t, 2] = v[t, 0]-v[t, 1]
        mask = atr <= np.quantile(atr, .4)
        v[t, 3] = auc(y[mask], q[idx][mask])
        v[t, 4] = auc(y[mask], atr[mask])
        top = np.array(orders[t], int)
        top = top[np.isfinite(db.net[top])]
        if len(top) > 2:
            v[t, 5] = auc((db.net[top] <= -.08)*1., q[top])
            v[t, 6] = auc((db.net[top] <= -.08)*1., db.x[top, 32])
            v[t, 7] = v[t, 5]-v[t, 6]
            v[t, 8] = auc(db.net[top], p[top])
    for w in ['full', 'main', 'early', 'pre', '2026']:
        s, e = db.span(*WINDOWS[w])
        z = v[s:e+1]
        emit('tail', period=w, n=np.isfinite(z[:, 5]).sum(),
             **dict(zip('net atr diff quietNet quietAtr topNet topAtr topDiff topWin'.split(),
                        [summarize(x) for x in z.T])))


def audit(db):
    orders = db.top(db.base)
    pred, _, _ = fit_years(db, [('ctx', context, (64, 32, 16), 3, False)])
    prob = pred['ctx'][:, 0]
    risk = pred['ctx'][:, 3]
    picks, controls, dates = gate_test(db, prob, orders)
    check = simulate(db, picks, WINDOWS['main']).metrics()
    neural_replication('ctx60', 'main', check, dict(n=130, win=65.3846154, avg=4.2228382))
    assert all(pick == [i for i in row if prob[i] >= .60] for row, pick in zip(orders, picks))
    randomize(db, orders, picks)
    downside(db, orders, pred['ctx'])
    specs = {'B': (orders, BASE, {}), 'ctx60': (picks, BASE, {}),
             'sameN': (controls, BASE, {}), 'sameDay': (dates, BASE, {})}
    for threshold in [.50, .55, .575, .625, .65]:
        specs[f'p{threshold}'] = (selected(orders, prob >= threshold), BASE, {})
    # Risk filters have shadow portfolios with the same daily capacity,
    # discarding the same fraction via simple ATR or model tail forecasts.
    for key, values in [('tail', risk), ('atr', db.x[:, 32])]:
        for n in [5, 8]:
            top = []
            for row in orders:
                cohort = set(sorted(row, key=lambda i: values[i])[:n])
                top.append([i for i in row if i in cohort])
            specs[key+str(n)] = (top, BASE, {})
        for name, width in [('trim', .1), ('skip', .2)]:
            screen = (values if key == 'tail' else 2.5*values) < width
            specs[key+name] = (selected(orders, screen), BASE, {})
    compare(db, specs)
