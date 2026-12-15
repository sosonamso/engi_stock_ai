"""Shorter, lagged investor samples. Isolate the incremental value of new inputs."""
import numpy as np

from investor_study import raw_factors, annual, basis
from score10 import percentiles
from .account import BASE
from .data import SEG, C
from .diagnostics import diagnostics, calendar
from .evaluate import compare, emit
from .research import fit_years, context

PERIODS = {'late': (2024, 2026), 'first2': (2024, 2025), **{str(i): (i, i) for i in (2024, 2025, 2026)}}


def extract(db, lag):
    assert lag >= 1
    rows = np.load(db.root / 'flow.npy', mmap_mode='r')
    start = int(rows[0, 0])
    raw = np.full((db.days-start, db.lut.shape[1], 4), np.nan)
    raw[rows[:, 0].astype(int)-start, rows[:, 1].astype(int)] = rows[:, 2:]
    signals = np.zeros((db.n, 20))
    good = np.zeros(db.n, bool)
    for t in np.flatnonzero(db.year >= 2023):
        if t-lag-19 < start:
            continue
        q = t-lag-start
        sl = db.sl(t)
        k = db.sid[sl]
        batch = raw[q-19:q+1, k].transpose(1, 0, 2)
        opening = db.tape[db.lut[t-lag-20, k]]
        closing = db.tape[db.lut[t-lag, k]]
        mask = (np.isfinite(batch).all((1, 2)) & (batch[:, :, 0] > 0).all(1)
                & (opening[:, SEG] == db.tape[db.lut[t, k], SEG]) & (opening[:, C] > 0))
        if mask.sum() >= 30:
            ret = closing[mask, C]/opening[mask, C]-1
            signals[sl][mask] = percentiles(raw_factors(batch[mask], ret))
            good[sl] = mask
    emit('coverage', lag=lag, known=good.sum(), total=(db.year[db.t] >= 2023).sum())
    return signals, good


def joint(db, z, valid, past, half=None):
    """B + investor powers with distinct penalty scales. Zero is neutral for missing rows."""
    score = np.full(db.n, np.nan)
    hist = {}
    weights = None
    for t in np.flatnonzero(db.year >= 2023):
        year = db.year[t]
        if year != db.year[t-1] and year >= 2024:
            gram = np.zeros((350, 350))
            rhs = np.zeros(350)
            def scale(m):
                return 1. if not half else 2**(-(year-1-m)/half)
            for (s, m), (g, v) in past.items():
                if s >= (2011 if half else 2014) and s < 2023 and m < year:
                    gram[:250, :250] += g*scale(m)
                    rhs[:250] += v*scale(m)
            for m, (g, v) in hist.items():
                if m < year:
                    gram += g*scale(m)
                    rhs += v*scale(m)
            w, weights = annual(gram, rhs)
        sl = db.sl(t)
        a = db.design(t)
        b = basis(z[sl], db.breadth[t])
        ok = valid[sl]
        if ok.any():
            b[ok] -= b[ok].mean(0)
        if weights is not None:
            score[sl] = a@weights[:250]+b@weights[250:]
            anchor = db.base if half is None else db.windows['H3']
            np.testing.assert_allclose(a@w, anchor[sl], atol=1.e-10)
        if t+20 < db.days and db.year[t+20] < 2026:
            y = db.utility[sl]
            keep = np.isfinite(y)
            if keep.sum() < 100:
                continue
            x = np.column_stack([a, b])[keep]
            x -= x.mean(0)
            m = db.year[t+20]
            if m not in hist:
                hist[m] = [np.zeros((350, 350)), np.zeros(350)]
            hist[m][0] += x.T@x/len(x)
            hist[m][1] += x.T@(y[keep]-y[keep].mean())/len(x)
    return score


def flow_study(db):
    past = db.train_b(history_only=True)
    b = calendar(db, db.base)
    specs = {k: (db.top(s), BASE, {}) for k, s in db.windows.items()}
    for lag in [2, 1]:
        z, ok = extract(db, lag)
        for suffix, half in [('', None), ('H', 3)]:
            scores = joint(db, z, ok, past, half)
            specs[f'joint{lag}'+suffix] = (db.top(scores), BASE, {})
        if lag == 2:
            del z
    def extra(db, ix):
        return np.column_stack([context(db, ix)[0], z[ix]]).astype('f4'), None
    models = [('linearFlow', extra, (), 1, False),
              ('priceShort', context, (32, 16), 3, False),
              ('flowNet', extra, (32, 16), 3, False)]
    pred, seeds, prior = fit_years(db, models, first=2024, start=2023, count=160, epochs=10)
    diagnostics(db, pred, prior, PERIODS)
    from .network import expected
    for name, p in pred.items():
        raw = expected(p)[1]
        specs[name] = (db.top(raw), BASE, {})
        specs[name+'_blend'] = (db.top(.8*b+.2*calendar(db, raw)), BASE, {})
    for name, s in seeds.items():
        specs[name] = (db.top(s), BASE, {})
    compare(db, specs, windows=PERIODS)
