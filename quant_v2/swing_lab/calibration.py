"""Learn a probability scale from prior out-of-year B shortlists only.

Raw net returns here are labels for the individual signals, not portfolio
performance. The shifted-date controls are descriptive, never trading rules.
"""
import numpy as np

from .account import BASE, simulate
from .data import HOLD
from .evaluate import compare, emit, resample, interval, validate_returns, WINDOWS
from .network import expected, sigmoid
from .research import fit_years, context
from .vintage import COMPARE


def forecast(x, y, out, binary):
    """Ridge slope(s) and unpenalized intercept. No test sample scaling."""
    loc, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1.e-8)
    def design(a):
        return np.column_stack((np.ones(len(a)), np.clip((a-loc)/scale, -5, 5)))
    a, b = design(x), design(out)
    penalty = np.diag(np.r_[0., np.full(x.shape[1], .01*len(y))])
    if not binary:
        coef = np.linalg.solve(a.T@a+penalty, a.T@y)
        return np.maximum(.0001, b@coef)
    coef = np.zeros(a.shape[1])
    for _ in range(20):
        p = sigmoid(a@coef)
        grad = a.T@(p-y) + penalty@coef
        hess = (a.T*(p*(1-p)))@a+penalty
        delta = np.linalg.solve(hess, grad)
        coef -= delta
        if np.linalg.norm(delta) < 1.e-8:
            break
    return sigmoid(b@coef)


def transform(raw, simple, y, past, now):
    """Separate calibration for each of the four heads using historic forecasts."""
    out = {k: [] for k in ['prior', 'marketATR', 'scaled']}
    for j in range(4):
        mask = past.copy()
        if j == 1:
            mask &= y > 0
        elif j == 2:
            mask &= y <= 0
        binary = j in (0, 3)
        t = y[mask]
        target = ((t > 0) if j == 0 else (t <= -.08) if j == 3 else np.abs(t)).astype(float)
        out['prior'].append(np.full(now.sum(), target.mean()))
        def input_value(take):
            x = raw[take, j].astype(float)
            if binary:
                p = np.clip(x, 1e-6, 1-1.e-6)
                x = np.log(p/(1-p))
            return x[:, None]
        out['scaled'].append(forecast(input_value(mask), target, input_value(now), binary))
        out['marketATR'].append(forecast(simple[mask], target, simple[now], binary))
    return {k: np.column_stack(a) for k, a in out.items()}


def shifted(gate, groups, rng):
    """Rotate by a random offset among B-eligible sessions within each year."""
    result = np.zeros_like(gate, dtype=bool)
    for days in groups:
        if len(days):
            result[days] = np.roll(gate[days], rng.integers(len(days)))
    return result


def calendar_check(db, gate, short, trials=500):
    """Same number of allowed signal dates by year, same cyclic gaps in eligible time.
    These simulations are counterfactuals, not p-values adjusted for model search.
    """
    eligible = np.array([bool(a) for a in short])
    assert not (gate & ~eligible).any()
    groups = [np.flatnonzero(eligible & (db.year == yr)) for yr in range(2016, 2027)]
    rng = np.random.default_rng(21612)
    fields = ['cagr', 'dd', 'n', 'win', 'avg', 'exposure', 'total', 'sharpe']
    tests = ['long', 'main']
    values = {w: [] for w in tests}
    for i in range(trials+1):
        keep = gate if not i else shifted(gate, groups, rng)
        assert keep.sum() == gate.sum()
        orders = [a if ok else () for ok, a in zip(keep, short)]
        for w in tests:
            r = simulate(db, orders, COMPARE[w])
            metrics = r.metrics()
            values[w].append([metrics[k] for k in fields])
    for w in tests:
        actual, dist = values[w][0], np.asarray(values[w][1:])
        assert np.isfinite(dist).all()
        emit('rotation', period=w, trials=trials, fields=fields, actual=actual,
             dist=np.percentile(dist, [2.5, 50, 97.5], axis=0),
             above=(dist >= actual).sum(axis=0))


def calibration_summary(db, ii, predictions):
    t = db.t[ii]
    y = db.net[ii]
    ok = np.isfinite(y) & (db.year[t] >= 2019)
    def score(pred):
        p, g, loss, tail = pred.T
        return np.column_stack(((p-(y>0))**2, (expected(pred)[0]-y)**2,
                                (tail-(y <= -.08))**2,
                                np.where(y > 0, (g-y)**2, np.nan),
                                np.where(y <= 0, (loss+y)**2, np.nan)))
    def summary(sample, mask, days, start, end):
        i = days[mask]-start
        z = sample[mask]
        nums = np.bincount(i, weights=z, minlength=end-start+1)
        dens = np.bincount(i, minlength=end-start+1)
        with np.errstate(invalid='ignore', divide='ignore'):
            return [z.mean(), *interval(resample(nums)/resample(dens))]
    scored = {k: score(v) for k, v in predictions.items()}
    for w in ['full','early','pre','main','2026']:
        start, end = db.span(*WINDOWS[w])
        active = ok & (t >= start) & (t <= end)
        for mode, pred in predictions.items():
            p = pred[:, 0]
            assert np.isfinite(p[active]).all()
            for name, a, h in zip(['brier', 'evMSE', 'tailBrier', 'gainMSE', 'lossMSE'],
                                  scored[mode].T, scored['raw'].T):
                mask = active & np.isfinite(a)
                assert np.array_equal(mask, active & np.isfinite(h))
                emit('score', period=w, mode=mode, metric=name, n=mask.sum(),
                     value=a[mask].mean(), gainRaw=summary(h-a, mask, t, start, end),
                     gainPrior=summary(scored['prior'][:, ['brier','evMSE','tailBrier',
                                             'gainMSE','lossMSE'].index(name)]-a, mask, t, start, end))
            for cut, lo, hi in [('all',0.,1.01), ('low',0.,.45), ('45',.45,.5),
                                ('50',.5,.55), ('55',.55,.60), ('60',.60,1.01),
                                ('same60',0.,1.01)]:
                group = active & (p >= lo) & (p < hi)
                if cut == 'same60':
                    group &= predictions['raw'][:,0] >= .60
                if not group.any():
                    emit('calibration', period=w, mode=mode, band=cut, n=0, days=0)
                    continue
                win = y > 0
                emit('calibration', period=w, mode=mode, band=cut, n=group.sum(),
                     days=len(np.unique(t[group])), forecast=100*p[group].mean(),
                     actual=summary(win*100., group, t, start, end),
                     error=summary((p-win)*100., group, t, start, end),
                     modelEV=100*expected(pred[group])[0].mean(), tradeEV=100*y[group].mean())


def calibration(db):
    db.train_b(first=2016)
    base = db.top(db.base)
    validate_returns(db, base)
    safe = []
    for row in base:
        choose = set(sorted(row, key=lambda k: db.x[k, 32])[:8])
        safe.append([k for k in row if k in choose])
    raw = fit_years(db, [('ctx', context, (64, 32, 16), 3, False)], first=2016)[0]['ctx']
    ii = np.asarray([k for a in base for k in a])
    t = db.t[ii]
    obs = db.net[ii]
    simple = np.column_stack([db.breadth[t], np.log(db.x[ii, 32])])
    preds = {'raw': raw[ii].astype(float)}
    for yr in range(2019, 2027):
        now = db.year[t] == yr
        past = np.isfinite(obs) & (t+HOLD < db.span(yr, yr)[0])
        assert (t[past]+HOLD).max() < t[now].min()
        for mode, values in transform(preds['raw'], simple, obs, past, now).items():
            if mode not in preds:
                preds[mode] = np.full((len(ii),4), np.nan)
            preds[mode][now] = values
        emit('refit', year=yr, n=past.sum(), first=db.dates[t[now].min()],
             last_maturity=db.dates[(t[past]+HOLD).max()])
    calibration_summary(db, ii, preds)
    specs = {'B': (base, BASE, {}), 'atr8': (safe, BASE, {})}
    for mode in ['raw', 'scaled', 'marketATR']:
        scores = np.full(db.n, np.nan)
        scores[ii] = preds[mode][:,0]
        flags = np.array([np.any(scores[row] >= .60) if row else False for row in base])
        if mode == 'raw':
            calendar_check(db, flags, safe)
        if mode != 'raw':
            specs[mode+'60'] = ([[k for k in a if scores[k] >= .60] for a in base], BASE, {})
        specs[mode+'Day'] = ([a if ok else [] for ok, a in zip(flags, safe)], BASE, {})
    m = simulate(db, specs['rawDay'][0], COMPARE['long']).metrics()
    # Do not discard a different result if floating-point dispatch changes a gate.
    # Still require exact B reproduction in compare and trade-level validation.
    emit('recheck', mode='dayATR', period='long', n=m['n'], win=m['win'],
         referenceN=274, referenceWin=64.2335766, total=m['total'])
    assert m['n'] > 0 and np.isfinite(m['avg'])
    compare(db, specs)
