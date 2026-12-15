"""Interpret chart rules and learn the order of the last 60 sessions.

Each of the 12 bars spans 5 consecutive sessions ending at the signal close.
Runs on the verified adjusted series. No stock names or forward data in input.
"""
import numpy as np

from .account import BASE
from .data import SEG, O, C, H, L, VOL
from .diagnostics import summarize
from .evaluate import emit, compare, WINDOWS
from .research import compare_models, context


def candles(path):
    """N x 61 x 7 with one leading anchor session. Dimensionless OHLCV."""
    w = path[:, 1:].reshape(len(path), 12, 5, 7)
    prev = path[:, :-1:5, C]
    op = w[:, :, 0, O]
    hi = w[:, :, :, H].max(2)
    lo = w[:, :, :, L].min(2)
    cl = w[:, :, -1, C]
    vol = w[:, :, :, VOL].mean(2)
    rng = np.maximum(hi-lo, .000001*cl)
    loc = (2*cl-hi-lo)/rng
    return np.stack([np.log(x/prev) for x in (op, hi, lo, cl)]
                    + [np.log(vol/vol.mean(1, keepdims=True)), loc], axis=2)


def indicators(db):
    seq = np.empty((db.n, 12, 6), 'f4')
    signals = {k: np.zeros(db.n, bool) for k in
               ['trend', 'coil', 'pop', 'vcp', 'pull', 'dry', 'base', 'rebound', 'chase']}
    recent = []
    for t in range(db.days):
        sl = db.sl(t)
        ix = db.sid[sl]
        if not len(ix):
            continue
        assert t >= 219
        x, z = db.x[sl], db.z[sl]
        a = db.tape[db.lut[t-60:t+1, ix].T]
        assert (a[:, :, SEG] == a[:, :1, SEG]).all()
        seq[sl] = candles(a)
        if db.year[t] < 2018:
            continue
        c = db.tape[db.lut[t-219:t+1, ix].T, C]
        h, l, v = a[:, :, H], a[:, :, L], a[:, :, VOL]
        last = c[:, -1]
        ma50 = c[:, -50:].mean(1)
        ma150 = c[:, -150:].mean(1)
        ma200 = c[:, -200:].mean(1)
        trend = ((last > ma50) & (ma50 > ma150) & (ma150 > ma200) &
                 (ma200 > c[:, :200].mean(1)) & (z[:, 4] >= .4) &
                 (x[:, 24] >= -.25) & (x[:, 25] >= .30))
        width = 1-l[:, -30:].reshape(-1, 3, 10).min(2)/h[:, -30:].reshape(-1, 3, 10).max(2)
        contraction = (width[:, 0] > width[:, 1]) & (width[:, 1] > width[:, 2])
        dry = contraction & (x[:, 41] < .8) & (x[:, 26] >= -.08) & (x[:, 26] < 0)
        coil = trend & dry
        pop = (x[:, 26] >= 0) & (x[:, 40] >= 1.5)
        ready = set().union(*recent)
        vcp = pop & trend & np.array([k in ready for k in ix])
        recent = (recent+[set(ix[coil])])[-5:]
        # Test one contraction proxy, a post-surge low-volume dip, a quieter
        # pullback to a rising long average, a reversal, and a chase flag.
        pull = ((c[:, -6]/c[:, -21] >= 1.1) & (last/c[:, -6] <= .99) &
                (last > ma50) & (x[:, 41] < .8) & (x[:, 39] >= 0))
        base = ((ma50 > ma150) & (ma150 > ma200) & (abs(last/ma50-1) <= .03) &
                (v[:, -5:].mean(1) < v[:, -25:-5].mean(1)) & (x[:, 0] > 0))
        rebound = ((c[:, -2]/c[:, -12] < .9) & (x[:, 0] > 0) & (x[:, 39] >= .5))
        chase = (x[:, 1] >= .10) & (x[:, 40] >= 1.5)
        for k, flag in zip(signals, [trend, coil, pop & trend, vcp, pull, dry, base, rebound, chase]):
            signals[k][sl] = flag
    assert np.isfinite(seq).all()
    return seq, signals


def explain(db, signals):
    """Like-for-like descriptions vs names on the same day in the same
    B-score and volatility quintiles. Comparisons are observational only.
    """
    from .diagnostics import ranks
    specs = {'B': (db.top(db.base), BASE, {})}
    masks = {k: np.full((db.days, 8), np.nan) for k in signals}
    for t in np.flatnonzero((db.year >= 2019) & db.allowed):
        sl = db.sl(t)
        y = db.net[sl]
        valid = np.isfinite(y)
        if not valid.any():
            continue
        group = np.floor(ranks(db.base[sl])*5/len(y)).astype(int)*5 + np.floor(ranks(db.x[sl, 32])*5/len(y)).astype(int)
        for k, raw in signals.items():
            take = raw[sl] & valid
            if not take.any():
                continue
            ctrl = ~raw[sl] & valid
            nc = np.bincount(group[ctrl], minlength=25)
            yc = np.bincount(group[ctrl], weights=y[ctrl], minlength=25)/np.maximum(1, nc)
            same = take & (nc[group] >= 3)
            delta = np.mean(y[same]-yc[group[same]]) if same.any() else np.nan
            masks[k][t] = (take.sum(), (y[take] > 0).sum(), y[take].sum(),
                           y[take & (y > 0)].sum(), y[take & (y <= 0)].sum(),
                           same.sum(), delta*100, (y[take] <= -.08).sum())
    for k, matrix in masks.items():
        specs['chart_'+k] = (db.top(db.base, mask=signals[k]), BASE, {})
        for w in ['early', 'pre', '2026', 'full', 'main']:
            t0, t1 = db.span(*WINDOWS[w])
            data = matrix[t0:t1+1]
            n, wins, net, gp, gl, control_n, _, tails = np.nansum(data, 0)
            if n >= 10:
                emit('pattern', mode=k, period=w, n=n, days=np.isfinite(data[:, 0]).sum(),
                     win=100*wins/n, avg=100*net/n, gain=100*gp/max(1, wins),
                     loss=-100*gl/max(1, n-wins), tail=100*tails/n, matched=control_n,
                     diff=summarize(data[:, 6]))
    compare(db, specs, stresses=False)


def chart_study(db):
    seq, signals = indicators(db)
    explain(db, signals)
    def flat(db, ix):
        return seq[ix].reshape(len(ix), -1), None
    def temporal(db, ix):
        return np.empty((len(ix), 0), 'f4'), seq[ix]
    def hybrid(db, ix):
        return context(db, ix)[0], seq[ix]
    # Destroy order in the first eleven bars, keep the most recent one.
    def scrambled(db, ix):
        x = seq[ix].copy()
        j = np.random.default_rng(8821).random((len(ix), 11)).argsort(axis=1)
        x[:, :11] = x[np.arange(len(ix))[:, None], j]
        return np.empty((len(ix), 0), 'f4'), x
    compare_models(db, [('linearChart', flat, (), 1, False),
                        ('cnn', temporal, (48, 24), 3, False),
                        ('hybrid', hybrid, (48, 24), 3, False),
                        ('scramble', scrambled, (48, 24), 1, False)])
