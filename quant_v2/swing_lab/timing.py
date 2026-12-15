"""Post-hoc timing audit: use the network only as a date filter, not a rank.
Years 2016–18 are also explored (not external confirmation). All symbols and
actual outcomes stay in memory. No entry may see the date-control matching.
"""
import numpy as np

from .research import fit_years, context, selected
from .account import simulate, BASE, EXITS, Costs
from .diagnostics import summarize
from .evaluate import neural_replication, compare, emit, validate_returns
from .vintage import COMPARE, DECAY
from .confirm import rolling


def day_controls(db, orders, gate):
    # Counterfactual descriptive study: compare dates to *other*, separated
    # dates from that year. Outcome-free matching; not used to predict.
    y = np.full(db.days, np.nan)
    risk = np.full(db.days, np.nan)
    for t, row in enumerate(orders):
        if not row:
            continue
        v = db.net[row]
        if np.isfinite(v).sum() < 5:
            continue
        y[t] = 100*np.nanmean(v)
        risk[t] = np.median(db.x[db.sl(t), 32])
    eligible = np.flatnonzero(np.isfinite(y))
    control = np.full((db.days, 5), np.nan)
    for t in eligible[gate[eligible]]:
        other = eligible[(db.year[eligible] == db.year[t]) & ~gate[eligible] & (np.abs(eligible-t) > 20)]
        if len(other) < 5:
            continue
        distance = np.sum(((db.breadth[other]-db.breadth[t])/.1)**2, 1)
        distance += ((risk[other]-risk[t])/.01)**2
        match = other[np.argsort(distance)[:5]]
        control[t] = [y[t], y[match].mean(), y[t]-y[match].mean(), db.breadth[t, 0], db.breadth[t, 1]]
    for w in ['prior', 'early', 'main', 'pre', 'full', 'long']:
        first, last = db.span(*COMPARE[w])
        sl = slice(first, last+1)
        live = np.isfinite(y[sl]) & gate[sl]
        z = control[sl]
        emit('dateControl', period=w, days=live.sum(), eligible=np.isfinite(y[sl]).sum(),
             maturityDays=int(np.isfinite(z[:, 0]).sum()), picked=summarize(z[:, 0]),
             control=summarize(z[:, 1]), gap=summarize(z[:, 2]), breadth=np.nanmean(z[:, 3:], 0))


def timing(db):
    db.train_b(first=2016, decay=DECAY)
    base = db.top(db.base)
    validate_returns(db, base)
    pred, _, _ = fit_years(db, [('ctx', context, (64, 32, 16), 3, False)], first=2016)
    p = pred['ctx'][:, 0]
    q = pred['ctx'][:, 3]
    maximum = np.array([max(p[r]) if r else -1 for r in base])
    gate = maximum >= .60
    day_controls(db, base, gate)
    def restrict(row, flag):
        return [r if f else [] for r, f in zip(row, flag)]
    def trim(rows, sort_by):
        result = []
        for row in rows:
            keep = set(sorted(row, key=lambda k: sort_by[k])[:8])
            result.append([k for k in row if k in keep])
        return result
    same = restrict(base, gate)
    atr = trim(base, db.x[:, 32])
    atr_day = restrict(atr, gate)
    prob_only = selected(base, p >= .60)
    broad, slow = db.breadth.T
    specs = {'B': (base, BASE, {}), 'ctx60': (prob_only, BASE, {}), 'sameDay': (same, BASE, {}),
             'dayATR': (atr_day, BASE, {}), 'dayTail': (trim(same, q), BASE, {}),
             'dayTight': (same, EXITS['tight'], {}), 'dayTen': (same, EXITS['tp10'], {}),
             'dayTwenty': (same, EXITS['tp20'], {}), 'dayRisk': (same, BASE, dict(risk_budget=.005)),
             'dayWeak': (restrict(base, slow <= .35), BASE, {}),
             'dayStrong': (restrict(base, slow >= .65), BASE, {}),
             'dayCross': (restrict(base, np.r_[False, broad[:-1] < .5]), BASE, {}),
             'dayThree': ([r if r and (p[r] >= .6).sum() >= 3 else [] for r in base], BASE, {}),
             'atr8': (atr, BASE, {}), 'dayCombo': ([b if f else a for a,b,f in zip(atr,base,gate)], BASE, {}),
             'protect': (base, BASE, dict(risk_budget=.005)),
             'halfNormal': (base, BASE, dict(unit=lambda ix: .10 if gate[db.t[ix]] else .05))}
    for threshold in (.55, .575, .625, .65):
        specs['gate'+str(threshold)] = (restrict(base, maximum >= threshold), BASE, {})
    # Restrict each lot to 10% for the following comparisons, with no leverage.
    smooth = db.top(sum(db.windows[k] for k in DECAY)/len(DECAY), n=6)
    specs['meanCap'] = (smooth, BASE, dict(slots=6, unit=.10))
    specs['meanGate'] = (restrict(smooth, gate), BASE, dict(slots=6, unit=.10))
    check = simulate(db, same, COMPARE['main']).metrics()
    neural_replication('sameDay', 'main', check, dict(n=176, win=61.3636364))
    # Selection above a threshold must produce exactly the same dates as
    # comparison with the maximum score, independently of the trained weights.
    assert [bool(row) for row in prob_only] == [bool(row) for row in same]
    compare(db, specs, windows=COMPARE)
    focus = {k: specs[k] for k in ['B','sameDay','dayATR','dayCombo','dayRisk','dayTight','ctx60','protect','halfNormal']}
    rolling(db, focus, first=2016, sessions=504)
    for w in ['long','prior','full','main']:
        for k, (rows, rule, kw) in focus.items():
            for opt, costs in [('std', Costs()), ('hard', Costs(slip=.002, through=.002, cut=1., lag=2))]:
                a = simulate(db, rows, COMPARE[w], rule, costs, **kw)
                counts = a.block_stats()[:, 0]
                emit('timingStress', mode=k, period=w, test=opt, **a.metrics(),
                     daysEntered=(counts > 0).sum(), groups=(np.add.reduceat(counts, np.arange(0, len(counts), 20)) > 0).sum())
