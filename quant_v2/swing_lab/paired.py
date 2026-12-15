"""A fixed comparison of price sequence information, independent of timing rules.

Same observations, three initializations per model, identical epochs, execution
and date splits. The first 11 blocks can be permuted without changing their
contents or the most recent five sessions. No signal thresholds are fit.
"""
import numpy as np

from .account import BASE
from .chart import candles
from .data import SEG, O, C, H, L, VOL
from .diagnostics import auc, spearman
from .evaluate import emit, compare, validate_returns, resample, interval
from .network import expected
from .research import basic, fit_years


PAIRS = [('dense', 'linear'), ('dense', 'perm'), ('week', 'weekShuffle'),
         ('daily', 'dailyShuffle'), ('daily', 'week'), ('joined', 'dense')]
FIELDS = ('auc', 'ic', 'tail', 'shortlistAuc')


def detail(path):
    """Keep all 60 daily OHLC, volume and close locations in 12 x 30 features.

    There is no OHLC aggregation in this representation. The convolutions
    still advance by a block of five sessions to match the compressed control.
    """
    w = path[:, 1:]
    prev = path[:, :-1, C]
    cl, hi, lo, vol = (w[:, :, k] for k in (C, H, L, VOL))
    loc = (2*cl-hi-lo)/np.maximum(hi-lo, .000001*cl)
    data = np.stack([np.log(w[:, :, k]/prev) for k in (O, H, L, C)]
                    + [np.log(vol/vol.mean(1, keepdims=True)), loc], axis=2)
    return data.reshape(len(path), 12, 30)


def charts(db, ix, detailed, order=None):
    """Only load bars up to the signal itself, in bounded batches."""
    out = np.empty((len(ix), 12, 30 if detailed else 6), 'f4')
    for i in range(0, len(ix), 4096):
        rows = ix[i:i+4096]
        t = db.t[rows, None]+np.arange(-60, 1)
        assert np.min(t) >= 0
        path = db.tape[db.lut[t, db.sid[rows, None]]]
        assert (path[:, :, SEG] == path[:, :1, SEG]).all() and (path[:, 0, SEG] > 0).all()
        x = detail(path) if detailed else candles(path)
        if order is not None:
            x[:, :11] = x[np.arange(len(x))[:, None], order[rows]]
        out[i:i+len(rows)] = x
    assert np.isfinite(out).all()
    return out


def contrast(samples, block):
    """One simultaneous interval across six contrasts and four diagnostics.

    Missing AUC values (all winners, all losers) remain missing for both
    models. Each date has weight one. The same resampling indices apply to
    every column and estimates are formed on the intersection of valid dates.
    """
    matrix = np.column_stack([samples[k]-samples[j] for k, j in PAIRS])
    mask = np.isfinite(matrix)
    values = np.where(mask, matrix, 0.)
    count = mask.sum(0)
    assert count.min() > 0
    center = values.sum(0)/count
    with np.errstate(invalid='ignore', divide='ignore'):
        replays = resample(values, block)/resample(mask.astype(float), block)
    replays = replays[np.isfinite(replays).all(1)]
    assert len(replays) >= 3900
    sd = replays.std(0)
    error = np.abs(replays-center)/np.maximum(sd, 1.e-12)
    cutoff = np.percentile(error.max(1), 95)
    result = []
    for i, (a, b) in enumerate(PAIRS):
        for j, field in enumerate(FIELDS):
            col = len(FIELDS)*i+j
            margin = sd[col]*cutoff
            result.append(dict(mode=a, control=b, field=field, block=block, n=count[col],
                               effect=center[col], ci=interval(replays[:, col]),
                               simultaneous=[center[col]-margin, center[col]+margin]))
    return result


def paired(db):
    db.train_b()
    original = db.top(db.base)
    validate_returns(db, original)
    # A fixed permutation per sample, shared by all seeds, retrainings and
    # input representations. It does not depend on future trading outcomes.
    order = np.random.default_rng(8821).permuted(
        np.broadcast_to(np.arange(11, dtype='u1'), (db.n, 11)), axis=1)

    def reader(detailed, scrambled=False, joined=False):
        def fetch(panel, ix):
            x = panel.z[ix] if joined else np.empty((len(ix), 0), 'f4')
            return x, charts(panel, ix, detailed, order if scrambled else None)
        return fetch

    dense, cnn = (64, 32, 16), (48, 24)
    configs = [('linear', basic, (), 3, False), ('dense', basic, dense, 3, False),
               ('perm', basic, dense, 3, True),
               ('week', reader(False), cnn, 3, False),
               ('weekShuffle', reader(False, True), cnn, 3, False),
               ('daily', reader(True), cnn, 3, False),
               ('dailyShuffle', reader(True, True), cnn, 3, False),
               ('joined', reader(True, joined=True), dense, 3, False)]
    preds, _, _ = fit_years(db, configs, first=2022)
    start, end = db.span(2022, 2026)
    daily = {}
    specs = {'B': (original, BASE, {})}
    for name, p in preds.items():
        _, utility = expected(p)
        stats = np.full((end-start+1, len(FIELDS)), np.nan)
        for t in np.flatnonzero(db.allowed & (db.year >= 2022)):
            ix = np.arange(db.ptr[t], db.ptr[t+1])
            ix = ix[np.isfinite(db.net[ix])]
            if len(ix) < 10:
                continue
            assert np.isfinite(p[ix]).all()
            y = db.net[ix]
            top = np.asarray(original[t], int)
            top = top[np.isfinite(db.net[top])]
            stats[t-start] = (auc(y, p[ix, 0]), spearman(y, utility[ix]),
                              auc((y <= -.08).astype(float), p[ix, 3]),
                              auc(db.net[top], p[top, 0]) if len(top) >= 5 else np.nan)
        daily[name] = stats
        for year in [None, *range(2022, 2027)]:
            use = stats if year is None else stats[db.year[start:end+1] == year]
            emit('pairedModel', mode=name, period='main' if year is None else str(year),
                 n=np.isfinite(use).sum(0), **dict(zip(FIELDS, np.nanmean(use, axis=0))))
        specs[name] = (db.top(utility), BASE, {})
    for block in [20, 60]:
        for row in contrast(daily, block):
            emit('pairedDifference', **row)
    compare(db, specs, windows={'main': (2022, 2026)}, stresses=False)
