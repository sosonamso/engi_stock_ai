"""Signal-close breadth diagnostics for the original B account. Aggregates only."""
import json
from pathlib import Path
import sys
import traceback
import numpy as np


def emit(name, values):
    def clean(x):
        if isinstance(x, (list, tuple, np.ndarray)):
            return [clean(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return round(float(x), 9)
        if isinstance(x, np.integer):
            return int(x)
        return x
    print('BWIDTH', json.dumps([name, clean(values)], separators=(',', ':'), allow_nan=False), flush=True)


def classify(a, b):
    # a and b are fractions of eligible names over MA20 and MA60.
    row = np.searchsorted([.5, .6, .7, .8], a, side='right')
    col = np.select([b <= .35, b < .50, b < .65], [0, 1, 2], default=3)
    fine = np.select([b <= .35, b <= .40, b < .60, b < .65], [0, 1, 2, 3], default=4)
    return row, col, fine


def delta(x, lag):
    y = np.full(len(x), np.nan)
    y[lag:] = (x[lag:] - x[:-lag]).round(10)
    return y


def direction(d):
    return np.where(d >= .05, 2, np.where(d <= -.05, 0, 1))


def describe(closed, mask):
    idx, slot = np.where((closed[:, :, 1] > 0) & mask[:, None])
    days, counts = np.unique(idx, return_counts=True)
    if not len(idx):
        return [mask.sum(), 0, 0, 0] + [None] * 10
    r, reason, age = closed[idx, slot].T
    # Average across distinct signal dates as well as across individual entries.
    dm = np.add.reduceat(r, np.cumsum(counts) - counts) / counts
    return [mask.sum(), len(days), len(r), (r > 0).sum(), r.mean(), np.median(r),
            (reason == 2).sum(), (reason == 1).sum(), ((reason == 1) & (age <= 5)).sum(),
            age.mean(), dm.mean(), (reason == 4).sum(), (reason == 6).sum(), np.quantile(r, .1)]


def market_return(bars, rows, ptr, loc, start, h):
    # Freeze the universe at D. Exclude broken paths from this market proxy only.
    y = np.full(len(loc), np.nan)
    used = total = 0
    for t in range(start, len(loc)-h):
        j = loc[t]
        ids = rows[ptr[j]:ptr[j+1], 0].astype(int)
        if len(ids) < 10 or ids.min() < 0:
            raise ValueError('universe')
        o = bars[t+1, ids, 1]
        c = bars[t+h, ids, 2]
        ok = (bars[t, ids, 0] == bars[t+h, ids, 0]) & (o > 0) & (c > 0)
        used += ok.sum()
        total += len(ids)
        y[t] = (c[ok] / o[ok] - 1).mean()
    return y, used, total


def mstats(y, mask):
    v = y[mask & np.isfinite(y)]
    return [len(v), (v > 0).sum(), v.mean(), np.median(v)] if len(v) else [0, 0, None, None]


def brier(y, p):
    return ((y - p)**2).mean()


def forecast(years, a, b, da, db, y, h):
    # Forward-year linear probability diagnostics. Neither series changes B orders.
    actual = (y > 0).astype(float)
    features = np.column_stack([np.ones(len(y)), a, b, da, db])
    pred = np.full((len(y), 3), np.nan)
    usable = np.isfinite(y) & np.isfinite(features).all(axis=1)
    for year in range(2023, 2027):
        matured = np.arange(len(y)) + h < np.flatnonzero(years == year)[0]
        train = usable & matured
        test = usable & (years == year)
        if train.sum() < 500:
            raise ValueError('history')
        for q, k in enumerate((1, 3, 5)):
            w = np.linalg.lstsq(features[train, :k], actual[train], rcond=None)[0]
            pred[test, q] = (features[test, :k] @ w).clip(0., 1.)
    ok = usable & (years >= 2023)
    for tag, ix in [('all', ok), ('weak', ok & (b <= .35)), ('strong', ok & (b >= .65)),
                    ('gate', ok & (a >= .5))] + [(str(yr), ok & (years == yr)) for yr in range(2023, 2027)]:
        if not ix.any():
            continue
        z = actual[ix]
        values = [[((p >= .5) == z).mean(), brier(z, p)] for p in pred[ix].T]
        emit('forecast/%d/%s' % (h, tag), [len(z), z.mean(), *values])
    # Resample matched contiguous blocks, since adjacent forward paths overlap.
    rng = np.random.default_rng(20261211)
    diff = (pred[ok, 2] - actual[ok])**2 - (pred[ok, 1] - actual[ok])**2
    n = len(diff)
    starts = rng.integers(0, n, size=(5000, (n+39)//40))
    grid = ((starts[:, :, None] + np.arange(40)) % n).reshape(len(starts), -1)[:, :n]
    emit('brier/%d' % h, [diff.mean(), *np.quantile(diff[grid].mean(axis=1), [.025, .975])])


def episodes(closed, mask, gap):
    # Chain entries when their signal dates are at most 'gap' sessions apart.
    t, k = np.where((closed[:, :, 1] > 0) & mask[:, None])
    if not t.size:
        raise ValueError('no dates')
    r = closed[t, k, 0]
    groups = np.cumsum(np.r_[0, np.diff(t) > gap])
    count = int(groups.max()+1)
    size = np.bincount(groups)
    mean = np.bincount(groups, weights=r) / size
    win = np.bincount(groups, weights=(r > 0).astype(float)) / size
    loo = [r[groups != j].mean() for j in range(count)] if count > 1 else [None]
    return [count, len(r), size.max(), (mean > 0).sum(), mean.mean(), win.mean(),
            mean.min(), mean.max(), min(loo), max(loo)]


def trade_test(years, a, b, da, db, closed, gate):
    # Hold B fixed. Compare forecasts for its already-entered trades.
    # Each training date carries one unit of weight, regardless of position count.
    t, k = np.where((closed[:, :, 1] > 0) & (closed[:, :, 1] != 6))
    if not gate[t].all():
        raise ValueError('signal')
    target = (closed[t, k, 0] > 0).astype(float)
    end = t + closed[t, k, 2].astype(int)
    w = 1/np.sqrt(np.bincount(t)[t])
    X = np.column_stack([np.ones(len(t)), a[t], b[t], da[t], db[t]])
    if not np.isfinite(X).all():
        raise ValueError("missing history")
    scores = np.full((len(t), 3), np.nan)
    for year in range(2023, 2027):
        first = np.flatnonzero(years == year)[0]
        train = (end < first) & (t + 20 < first)
        valid = years[t] == year
        for j, width in enumerate((1, 3, 5)):
            coef = np.linalg.lstsq(X[train, :width]*w[train, None], target[train]*w[train], rcond=None)[0]
            scores[valid, j] = np.clip(X[valid, :width] @ coef, 0, 1)
    for tag in ['all', '2023', '2024', '2025', '2026']:
        ok = (years[t] >= 2023) if tag == 'all' else (years[t] == int(tag))
        y = target[ok]
        wt = w[ok]**2
        metrics = [[((p >= .5) == y).mean(), brier(y, p), np.average((p-y)**2, weights=wt)]
                   for p in scores[ok].T]
        emit('tradefore/'+tag, [len(y), len(np.unique(t[ok])), y.mean(), *metrics])


def robustness(closed, years, gate, a, b, da, db):
    natural = np.where(closed[:, :, 1:2] == 6, 0., closed)
    for name, region in [('weak', b <= .35), ('other', b > .35),
                         ('center', (a >= .6) & (a < .7) & (b >= .5) & (b < .65)),
                         ('joint', (da >= .05) & (db >= .05))]:
        mask = gate & region
        emit('natural/'+name, describe(natural, mask))
        for g in (10, 20, 40):
            emit('cluster/'+name+'/'+str(g), episodes(closed, mask, g))
    for name, region in [('all', gate), ('weak', gate & (b <= .35)), ('other', gate & (b > .35))]:
        for p, yr in [('all', years >= 2019), ('early', years <= 2023), ('late', years >= 2024)]:
            mask = region & yr
            emit('joint/'+name+'/'+p, [describe(closed, mask & (da >= .05) & (direction(db) == k))
                                        for k in range(3)])
    trade_test(years, a, b, da, db, closed, gate)


def turns(y, a, b, da, db, active, years, h):
    # Compare first cross of 50% and 5-day movements in the same 40%-60% band.
    # Yesterday is for classification; no future data is used to choose the dates.
    prev = np.r_[np.nan, a[:-1]]
    marks = [(a >= .5) & (prev < .5), (a < .5) & (prev >= .5),
             (a >= .4) & (a < .6) & (da >= .05), (a >= .4) & (a < .6) & (da <= -.05)]
    for tag, mask in [('all', active), ('early', active & (np.arange(len(y))+h < np.flatnonzero(years==2024)[0])),
                      ('late', active & (years>=2024))]:
        for name, region in [('all', mask), ('weak', mask & (b <= .35)), ('strong', mask & (b >= .65))]:
            emit('turn/%d/%s/%s' % (h, tag, name), [mstats(y, region & event) for event in marks])


def main():
    from entry_study import Study, BASE, training_input
    study = Study(*training_input())
    study.check('full')
    result, _, closed = study.run(BASE, 'full')
    np.testing.assert_allclose([result['trades'], result['win'], result['avg'], result['dd'], result['final']],
                               [929, 460/929, .018574286, -.191608038, 489430961.0849048], rtol=1e-6)
    emit('account', [result[k] for k in ('trades', 'win', 'avg', 'dd', 'final', 'cagr')])
    dates, ptr, meta = json.loads(Path('days.json').read_text())
    n = len(dates)
    lookup = {x[0]: j for j, x in enumerate(meta)}
    loc = np.array([lookup[d] for d in dates])
    a, b = np.load('market.npy')[loc, :2].T
    start, end, _ = study.windows['full']
    years = np.array([int(d[:4]) for d in dates])
    active = (np.arange(n) >= start) & (np.arange(n) < end)
    da, db = delta(a, 5), delta(b, 10)
    if dates != study.dates or not np.isfinite([a[active], b[active], da[active], db[active]]).all():
        raise ValueError('calendar')
    gate = active & (a >= .5)
    if not np.array_equal(gate[active], study.cap[active] > 0) or np.any(closed[~gate, :, 1]):
        raise ValueError('gate')
    row, col, fine = classify(a, b)
    speed = 3 * direction(da) + direction(db)
    runs = np.cumsum(gate & ~np.r_[False, gate[:-1]])
    cross = gate & np.r_[False, a[:-1] < .5]
    weak = gate & (b <= .35)
    emit('coverage', [active.sum()+1, gate.sum(), len(np.unique(runs[weak])),
                      len(np.unique(runs[weak & (closed[:, :, 1] > 0).any(axis=1)]))])
    periods = [('all', active), ('early', years <= 2023), ('late', years >= 2024),
               ('pre26', years < 2026), ('26', years == 2026)]
    for tag, period in periods:
        use = gate & period
        def group(name, code, size):
            emit(name+'/'+tag, [describe(closed, use & (code == k)) for k in range(size)])
        group('grid', (row-1)*4 + col, 16)
        group('five', fine, 5)
        group('speed', speed, 9)
        group('short', direction(da), 3)
        group('phase', col*3 + direction(da), 12)
        group('cross', cross.astype(int), 2)
        emit('total/'+tag, describe(closed, use))
    for yr in range(2019, 2027):
        emit('year/'+str(yr), [describe(closed, use & (years == yr)) for use in
                               [gate, weak, gate & (da >= .05), gate & (da <= -.05)]])
    emit('full_no_forced', describe(np.where((closed[:, :, 1:2] == 6), 0., closed), gate))
    robustness(closed, years, gate, a, b, da, db)
    rows = np.load('rows.npy', mmap_mode='r')
    for h in (5, 10, 20):
        y, used, total = market_return(study.ref.bars, rows, ptr, loc, start, h)
        emit('market/'+str(h), [used, total])
        for tag, period in periods[:3]:
            use = active & period
            if tag == 'early':
                use &= np.arange(n) + h < np.flatnonzero(years == 2024)[0]
            for name, code, count in [('phase', col*3+direction(da), 12), ('speed', speed, 9),
                                      ('state', ((b >= .65).astype(int)+(b > .35).astype(int))*9+speed, 27)]:
                emit('fwd/%d/%s/%s' % (h, name, tag), [mstats(y, use & (code == k)) for k in range(count)])
        turns(y, a, b, da, db, active, years, h)
        forecast(years, a, b, da, db, y, h)
    print('BWIDTH_COMPLETE', flush=True)


def checks():
    # Boundary ties, signed velocity, one signal with multiple entries, missing segment.
    np.testing.assert_equal(classify(np.array([.5, .7]), np.array([.35, .65]))[1], [0, 3])
    np.testing.assert_equal(direction(delta(np.array([.6, .55, .6, .6]), 1)[1:]), [0, 2, 1])
    c = np.zeros((2, 2, 3))
    c[0] = [[.1, 2, 3], [-.05, 1, 4]]
    c[1, 0] = [.2, 3, 20]
    np.testing.assert_allclose(describe(c, np.ones(2, bool))[:6], [2, 2, 3, 2, 1/12, .1])
    np.testing.assert_allclose(describe(c, np.ones(2, bool))[10], .1125)
    sample = np.zeros((23, 2, 3))
    sample[[0,21]] = c
    np.testing.assert_allclose(episodes(sample, np.ones(23, bool), 20)[:5], [2,3,2,2,.1125])
    bars = np.ones((4, 10, 6))
    bars[2, :, 2] = 1.1
    bars[2, 0, 0] = 2
    bars[2, 0, 2] = .4
    y, ok, tot = market_return(bars, np.arange(10)[:, None], [0, 10], [0]*4, 0, 2)
    np.testing.assert_allclose([y[0], ok, tot], [.1, 19, 20])


if __name__ == '__main__':
    try:
        checks()
        if sys.argv[1:] != ['--test']:
            main()
    except Exception as exc:
        print('BWIDTH_FAILED', type(exc).__name__, [f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
