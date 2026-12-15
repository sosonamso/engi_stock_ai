"""Hold the two previously inspected date signals fixed and partition eligible dates.

This is a conditional association audit, not an independent detection sample.
Predefined breadth gaps are 20pp (main) and 15pp (sensitivity). B order and the
low-ATR 8-name rule are unchanged. Only aggregate returns leave the runner.
"""
import numpy as np

from .account import BASE, simulate
from .diagnostics import summarize
from .evaluate import emit, compare, validate_returns, aggregate, interval, resample
from .research import fit_years, context
from .vintage import COMPARE


def partition(eligible, neural, breadth):
    cells = dict(both=eligible & neural & breadth, aiOnly=eligible & neural & ~breadth,
                 breadthOnly=eligible & ~neural & breadth, neither=eligible & ~neural & ~breadth)
    assert np.array_equal(sum(v.astype(int) for v in cells.values()), eligible.astype(int))
    return cells


def isolated(mask, hold=20):
    """Admit the first signal, then wait for the complete outcome horizon."""
    first = np.zeros_like(mask)
    next_allowed = 0
    for t in np.flatnonzero(mask):
        if t >= next_allowed:
            first[t] = True
            next_allowed = t+hold
    return first


def paired_daily(a, b, block):
    """Two mutually exclusive groups, resampling the same trading blocks."""
    def draw(v):
        with np.errstate(invalid='ignore', divide='ignore'):
            return resample(np.nan_to_num(v), block)/resample(np.isfinite(v).astype(float), block)
    return interval(draw(a)-draw(b))


def overlap(db):
    db.train_b(first=2016)
    base = db.top(db.base)
    validate_returns(db, base)
    safe = []
    for row in base:
        choose = set(sorted(row, key=lambda k: db.x[k, 32])[:8])
        safe.append([k for k in row if k in choose])
    pred = fit_years(db, [('ctx', context, (64, 32, 16), 3, False)], first=2016)[0]['ctx']
    gate = np.array([pred[r, 0].max() >= .60 if r else False for r in base])
    ok = np.asarray([bool(r) for r in safe])
    spread = db.breadth[:, 0]-db.breadth[:, 1]
    # Every candidate must have a known P&L to include the day in this descriptive
    # contrast. This filter is never applied to simulated orders.
    y = np.full(db.days, np.nan)
    for t in np.flatnonzero(ok):
        outcome = db.net[safe[t]]
        if np.isfinite(outcome).all():
            y[t] = outcome.mean()*100
    specs = dict(B=(base, BASE, {}), atr8=(safe, BASE, {}))
    def candidate(k, mask):
        specs[k] = ([a if f else [] for f, a in zip(mask, safe)], BASE, {})
    candidate('dayATR', gate)
    candidate('breadth20', ok & (spread >= .20))
    candidate('firstNet', isolated(gate))
    candidate('firstSpread', isolated(ok & (spread >= .20)))
    for cut in (20, 15):
        cells = partition(ok, gate, spread >= cut/100)
        for k, v in cells.items():
            candidate(k+str(cut), v)
        for w in ['long','prior','early','pre','main','full','2026']:
            first, last = db.span(*COMPARE[w])
            sl = slice(first, last+1)
            daily = {}
            for k, v in cells.items():
                obs = np.where(v[sl], y[sl], np.nan)
                daily[k] = obs
                r = simulate(db, specs[k+str(cut)][0], COMPARE[w])
                byday = r.block_stats()[:,0]
                pick = isolated(v[sl])
                t = obs[pick & np.isfinite(obs)]
                emit('overlap', period=w, cut=cut, mode=k, dates=v[sl].sum(),
                     complete=np.isfinite(obs).sum(), mean=summarize(obs),
                     isolated=len(t), first=t.mean() if len(t) else None,
                     days=(byday>0).sum(), active=(aggregate(byday, 20)>0).sum(),
                     trades=len(r.trades), wins=sum(p.pnl>0 for p in r.trades))
            for a, b in [('both','breadthOnly'), ('aiOnly','neither'),
                         ('both','aiOnly'), ('breadthOnly','neither')]:
                x, z = daily[a], daily[b]
                if np.isfinite(x).sum() < 5 or np.isfinite(z).sum() < 5:
                    continue
                emit('overlapContrast', period=w, cut=cut, mode=a, control=b,
                     delta=np.nanmean(x)-np.nanmean(z),
                     ci20=paired_daily(x,z,20), ci60=paired_daily(x,z,60))
    compare(db, specs, windows=COMPARE)
