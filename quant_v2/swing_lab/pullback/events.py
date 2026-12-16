"""All formation, confirmation and features are measurable at the signal close."""
from dataclasses import dataclass, fields
import numpy as np

from ..data import SEG, O, C, H, L, VOL


@dataclass(frozen=True)
class Events:
    ix: np.ndarray
    t: np.ndarray
    sid: np.ndarray
    peak: np.ndarray  # price on same adjusted scale as the tape
    day: np.ndarray   # date index of peak
    base: np.ndarray  # minimum close in 20 sessions before peak
    origin: np.ndarray  # date of first dip, unchanged on confirmation

    def __len__(self):
        return len(self.t)

    def subset(self, ii):
        return Events(*(getattr(self, f.name)[ii] for f in fields(self)))


def patterns(c):
    """31 closing prices per row, through and including the signal.
    Most recent 11-session closing high must have broken the prior 20-session
    closing high. A previously broken base cannot be resurrected on a bounce.
    """
    if c.ndim != 2 or c.shape[1] != 31:
        raise ValueError('31 closing prices required')
    age = np.argmax(c[:, -1:-12:-1], axis=1)
    rows = np.arange(len(c))
    peak = c[rows, 30-age]
    prev = c[rows[:, None], 30-age[:, None]+np.arange(-20, 0)]
    before = prev.min(1)
    low = np.where(np.arange(31) >= (30-age[:, None]), c, np.inf).min(1)
    ok = ((age >= 2) & (before > 0) & (peak > prev.max(1)) &
          (peak >= 1.20*before-1.e-9) & (c[:, -1] <= peak*.96+1.e-9) &
          (low >= peak*.88-1.e-9))
    return ok, age, peak, before


def find(db, cooldown=10):
    """Keep the first eligible dip per peak, then skip ten signal sessions.
    Do not consult next-day availability, outcomes, B or market gates.
    """
    chunks = []
    for i in range(0, db.n, 24000):
        ids = np.arange(i, min(i+24000, db.n))
        ids = ids[db.t[ids] >= 60]
        if not len(ids):
            continue
        t, k = db.t[ids], db.sid[ids]
        q = db.lut[t[:, None]+np.arange(-30, 1), k[:, None]]
        seg = db.tape[q, SEG]
        ok, age, high, low = patterns(db.tape[q, C])
        ok &= (seg[:, 0] > 0) & (seg == seg[:, :1]).all(1)
        chunks.append((ids[ok], (t-age)[ok], high[ok], low[ok]))
    if not chunks:
        chunks = [(np.empty(0, int), np.empty(0, int), np.empty(0), np.empty(0))]
    ix, day, high, low = map(np.concatenate, zip(*chunks))
    t, k = db.t[ix], db.sid[ix]
    prev = np.full(db.lut.shape[1], -10000, int)
    seen = np.full_like(prev, -1)
    keep = []
    for j, (d, s, p) in enumerate(zip(t, k, day)):
        if p <= seen[s]:
            continue
        seen[s] = p
        if d > prev[s]+cooldown:
            keep.append(j)
            prev[s] = d
    take = np.asarray(keep, int)
    return Events(ix[take], t[take], k[take], high[take], day[take], low[take], t[take])


def confirm(db, ev, window=5):
    """Additional experiment. New decision when the close exceeds yesterday's
    high while still below the old peak. Invalidate a breakdown or a new high.
    Require eligibility on that date. No retroactive entry at the dip.
    """
    active = np.ones(len(ev), bool)
    selected, sources = [], []
    for lag in range(1, window+1):
        ids = np.flatnonzero(active & (ev.t+lag < db.days))
        t, k = ev.t[ids]+lag, ev.sid[ids]
        q = db.tape[db.lut[t, k]]
        prior = db.tape[db.lut[t-1, k]]
        active[ids] &= ((q[:, SEG] > 0) & (q[:, SEG] == prior[:, SEG]) &
                        (q[:, C] >= ev.peak[ids]*.88) & (q[:, C] < ev.peak[ids]))
        fired = active[ids] & (q[:, C] > prior[:, H])
        active[ids[fired]] = False
        for j, d, s in zip(ids[fired], t[fired], k[fired]):
            match = np.flatnonzero(db.sid[db.sl(d)] == s)
            if len(match):
                selected.append(db.ptr[d]+match[0])
                sources.append(j)
    order = np.argsort(selected)
    ix = np.asarray(selected, int)[order]
    src = np.asarray(sources, int)[order]
    return Events(ix, db.t[ix], db.sid[ix], ev.peak[src], ev.day[src], ev.base[src], ev.t[src])


def shape(db, e):
    """Deterioration from peak vs impulse, daily rejection, structure and regime."""
    t, k = e.t, e.sid
    pos = t[:, None]+np.arange(-39, 1)
    a = db.tape[db.lut[pos, k[:, None]]]
    assert (a[:, :, SEG] == a[:, :1, SEG]).all() and (a[:, 0, SEG] > 0).all()
    o, c, h, l, v = a[:, :, [O, C, H, L, VOL]].transpose(2, 0, 1)
    now = c[:, -1]
    age = t-e.day
    post = pos > e.day[:, None]
    pre = (pos <= e.day[:, None]) & (pos > e.day[:, None]-5)
    swing = np.maximum(e.peak-e.base, 1.e-9)
    r = c/np.roll(c, 1, axis=1)-1
    def mean(x, mask):
        return (x*mask).sum(1)/mask.sum(1)
    end_low = np.where(post, l, np.inf).min(1)
    relvol = mean(v, post)/mean(v, pre)
    length = np.maximum(h-l, c*.0001)
    breadth = db.breadth
    return np.column_stack([
        age, e.peak/e.base-1, now/e.peak-1, (now-e.base)/swing,
        (end_low-e.base)/swing, now/end_low-1, np.log(relvol),
        np.log(v[:, -1]/mean(v, pre)), np.log(v[:, -1]/mean(v, post)),
        mean(r < 0, post), mean((h-l)/c, post),
        mean(np.abs(r), post), mean(r*v, post)/mean(v, post),
        mean(r, pre), mean(np.abs(r), pre), mean((h-l)/c, pre),
        mean((c-l)/length, post), (np.minimum(o, c)-l)[:, -1]/length[:, -1],
        (h-np.maximum(o,c))[:, -1]/length[:, -1], now/h[:, -2]-1,
        now/c[:, -5:].mean(1)-1, c[:, -5:].mean(1)/c[:, -10:-5].mean(1)-1,
        now/np.max(h[:, :-1], axis=1)-1, e.peak/now-1,
        breadth[t], breadth[t]-breadth[t-1], breadth[t]-breadth[t-5],
        breadth[t]-breadth[t-20], breadth[t]-breadth[e.day]
    ])


def charts(db, ix, steps=40):
    """Daily OHLCV path. Normalize each bar with information already available.
    Add contemporaneous breadth. No pooling of later bars into the inputs.
    """
    t = db.t[ix, None]+np.arange(-steps-19, 1)
    assert t.min() >= 0
    a = db.tape[db.lut[t, db.sid[ix, None]]]
    assert (a[:, :, SEG] == a[:, :1, SEG]).all() and (a[:, 0, SEG] > 0).all()
    o, c, h, l, v = a[:, :, [O, C, H, L, VOL]].transpose(2, 0, 1)
    def avg(x):
        return np.lib.stride_tricks.sliding_window_view(x[:, :-1], 20, axis=1).mean(2)
    prev = c[:, 19:-1]
    end = c[:, 20:]
    bars = [np.log(x[:, 20:]/prev)/.04 for x in (o,h,l,c)]
    bars.extend([np.log(v[:, 20:]/avg(v)), np.log(end/avg(c))/.10,
                 (end-o[:, 20:])/np.maximum((h-l)[:, 20:], end*.0001),
                 (db.breadth[t[:, 20:], 0]-.5)*4])
    return np.clip(np.stack(bars, axis=2), -5, 5).astype('f4')


def features(db, e):
    xx, paths = [], []
    for i in range(0, len(e), 2048):
        b = e.subset(slice(i, i+2048))
        xx.append(np.column_stack([db.z[b.ix], db.x[b.ix][:, [0,1,2,3,4,20,21,23,24,
                                                                 26,30,32,33,36,37,38,40,41,44]],
                                    shape(db, b)]).astype('f4'))
        paths.append(charts(db, b.ix))
    x, seq = np.vstack(xx), np.vstack(paths)
    assert np.isfinite(x).all() and np.isfinite(seq).all()
    return x, seq
