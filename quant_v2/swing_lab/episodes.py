"""Frozen follow-up. Account cutoffs, event dependence and same-date controls.

No threshold search. The final 20 sessions supply exit prices only. All
comparisons use the same stop, take profit and horizon. No weights fitted.
"""
import numpy as np

from .account import simulate, Costs
from .data import HOLD
from .diagnostics import ranks, summarize
from .evaluate import emit, validate_returns
from .overlap import isolated
from .research import fit_years, context
from .vintage import COMPARE


def clusters(mask):
    """Transitive groups of signals with overlapping forward windows."""
    stamps = np.flatnonzero(mask)
    if not len(stamps):
        return []
    return np.split(stamps, np.flatnonzero(np.diff(stamps) >= HOLD)+1)


def floor_group(a):
    return np.minimum(4, (ranks(a)*5/len(a)).astype(int))


def controls(outcome, atr, amount, banned, picks):
    """Match using the signal day's full cross-section, then measure P&L.
    All B top ten are excluded from controls. Group counts of at least three.
    """
    cell = floor_group(atr)*5 + floor_group(amount)
    valid = np.isfinite(outcome)
    ctrl = valid.copy()
    ctrl[banned] = False
    counts = np.bincount(cell[ctrl], minlength=25)
    if (counts[cell[picks]] < 3).any() or not valid[picks].all():
        return None
    y = outcome[picks].mean()
    reference = np.bincount(cell[ctrl], weights=outcome[ctrl], minlength=25)
    matched = (reference[cell[picks]] / counts[cell[picks]]).mean()
    return [y, outcome[ctrl].mean(), matched, y-outcome[ctrl].mean(), y-matched]


def decompose(flags, result):
    """Non-overlapping periods in the account, reset only for analysis."""
    sets = clusters(flags)
    if not sets:
        return dict(cycles=0, positive=0)
    # Index 0 of series() is the signal-day account return. Orders fill the next day.
    cut = [v[0]+1 for v in sets]
    logs = np.add.reduceat(np.log1p(result.series()), cut)
    np.testing.assert_allclose(logs.sum(), np.log(result.nav[-1]/result.nav[0]), atol=1e-8)
    return dict(cycles=len(sets), positive=(logs>0).sum(),
                best=100*np.expm1(logs.max()), worstCycle=100*np.expm1(logs.min()),
                noBest=100*np.expm1(logs.sum()-logs.max()),
                noTwo=100*np.expm1(np.sort(logs)[:-2].sum()) if len(logs)>2 else None,
                medianCycle=100*np.expm1(np.median(logs)))


def episodes(db):
    db.train_b(first=2016)
    top = db.top(db.base)
    validate_returns(db, top)
    safe = []
    for row in top:
        choose = set(sorted(row, key=lambda k: db.x[k, 32])[:8])
        safe.append([k for k in row if k in choose])
    valid = np.array([bool(r) for r in top])
    net = fit_years(db, [('ctx', context, (64, 32, 16), 3, False)], first=2016)[0]['ctx']
    gate = np.array([net[r, 0].max() >= .60 if r else False for r in top])
    wide = valid & (db.breadth[:, 0]-db.breadth[:, 1] >= .20)
    masks = dict(B=valid, atr8=valid, dayATR=gate, breadth20=wide, both20=gate & wide,
                 aiOnly20=gate & ~wide, breadthOnly20=wide & ~gate)
    d = np.full((db.days, 5), np.nan)
    for t in np.flatnonzero(valid):
        sl = db.sl(t)
        v = controls(db.net[sl], db.x[sl, 32], db.x[sl, 44],
                     np.asarray(top[t])-sl.start, np.asarray(safe[t])-sl.start)
        if v is not None:
            d[t] = np.array(v)*100
    for w in ['long','prior','early','pre','main','full','2026']:
        first, last = db.span(*COMPARE[w])
        days = np.arange(db.days)
        for mode, flags in masks.items():
            choices = top if mode=='B' else safe
            def run(use, cost=Costs()):
                orders = [r if ok else [] for ok,r in zip(use, choices)]
                return simulate(db, orders, COMPARE[w], costs=cost)
            base = run(flags).metrics()
            if w=='main' and mode=='B':
                np.testing.assert_allclose([base['n'], base['total']], [552, 152.11857], atol=.00001)
            fully = flags & (days >= first) & (days+HOLD <= last)
            r = run(fully)
            a = r.metrics()
            assert not a['end']
            hard = run(fully & (days+HOLD+1<=last), Costs(slip=.002, through=.002,
                                                        cut=1., lag=2)).metrics()
            assert not hard['end']
            emit('mature', mode=mode, period=w, original=base['total'], originalN=base['n'],
                 forced=base['end'], **a, stress=hard['total'], stressCagr=hard['cagr'],
                 stressDD=hard['dd'], stressWin=hard['win'], stressN=hard['n'])
            if mode == 'B':
                continue
            dates = slice(first,last+1)
            segregated = isolated(fully)
            isolated_r = run(segregated)
            isolate = isolated_r.metrics()
            emit('episode', mode=mode, period=w, signals=fully.sum(),
                 **decompose(fully[dates], r), solitary=segregated.sum(),
                 separateTrades=isolate['n'], separateTotal=isolate['total'],
                 separateAvg=isolate['avg'], separateWin=isolate['win'])
            for title, ix in [('all', fully), ('first', segregated)]:
                paths = np.where(ix[dates,None], d[dates], np.nan)
                out = paths[np.isfinite(paths[:,0])]
                if not len(out):
                    continue
                emit('marketComparison', period=w, mode=mode, scope=title,
                     observations=ix.sum(), usable=len(out), positive=(out[:,0]>0).sum(),
                     beats=(out[:,4]>0).sum(), averages=out.mean(0),
                     marketCI=summarize(paths[:,3]), matchedCI=summarize(paths[:,4]),
                     trimmed=out[:,4].sum()-out[:,4].max() if len(out)>1 else None)
