"""Point-in-time features. Never commit, print or upload the local panel."""
from functools import partial
import csv
import io
import os
from pathlib import Path
import sys
import traceback

import numpy as np

import b_web as b
from swing_sim import tax

START = '20100104'
END = '20261214'
FEE = .00015
SLIP = .0005
HOLD = 20
# The zero bar is missing. Nonzero rows are segment, adjusted O/C/H/L,
# raw open and adjusted volume. Symbols are integer aliases, not predictors.
SEG, O, C, H, L, RAW, VOL = range(7)


def folder():
    return Path(os.environ['RUNNER_TEMP']) / 'swing-lab-private'


def save_panel(frames, root, flow=None, *, end=END):
    ids, dates, sid, lengths, obs, raw = {}, [], [], [0], [], []
    offsets = [0]
    stamps = []
    with (root / 'tape').open('wb') as tape:
        np.zeros(7, dtype=np.float64).tofile(tape)
        for (day, px, keys, x, _), _ in frames:
            if day > end:
                continue
            assert not dates or dates[-1] < day
            dates.append(day)
            rows = [(ids.setdefault(k, len(ids)), int(p[0]), *p[1:6], p[9]*p[5]/p[1])
                    for k, p in px.items() if p]
            values = np.asarray(rows, dtype=np.float64)
            assert np.isfinite(values).all() and np.all(values[:, 1:] > 0)
            values[:, 1:].tofile(tape)
            obs.append(values[:, 0].astype('i4'))
            offsets.append(offsets[-1]+len(rows))
            complete = np.isfinite(x).all(1)
            if day >= '20140101':
                assert complete.all() and len(keys) >= 100
            if complete.sum() < 2:
                complete[:] = False
            ix = np.array([ids[k] for k in keys], dtype='i4')[complete]
            sid.append(ix)
            raw.append(x[complete].copy())
            lengths.append(len(ix))
            if flow is not None and day in flow:
                for k, p in px.items():
                    code = k[1].decode('ascii')
                    if p and code in flow[day] and p[9] > 0:
                        stamps.append((len(dates)-1, ids[k], *flow[day][code]))
                del flow[day]
    assert dates[0] == START and dates[-1] == end
    lut = np.zeros((len(dates), len(ids)), dtype='i4')
    for t, js in enumerate(obs):
        lut[t, js] = np.arange(1+offsets[t], 1+offsets[t+1])
    np.save(root / 'lut.npy', lut)
    np.save(root / 'x.npy', np.vstack(raw))
    np.savez(root / 'order.npz', dates=dates, sid=np.concatenate(sid), ptr=np.cumsum(lengths))
    if flow is not None:
        np.save(root / 'flow.npy', np.array(stamps, 'f8'))
    print('PANEL_OK', dates[0], dates[-1], len(dates), sum(lengths), len(stamps), flush=True)


def restore(with_flow=False, prospect=False, *, peers=False):
    os.umask(0o077)
    root = folder()
    root.mkdir(mode=0o700)
    store = b.Draft()
    key = os.environ['KRX_TOKEN'].strip()
    if prospect:
        from .prospect import prepare
        import collect
        return prepare(store,key,collect.today())
    flow = None
    if with_flow:
        import investor_input
        flow = {day: {} for day in investor_input.DATES}
        payload = store.read(investor_input.LABEL, key)['rows.csv']
        for code, day, vol, foreign, inst, program in csv.reader(io.TextIOWrapper(io.BytesIO(payload), encoding='utf8')):
            if day in flow and int(vol) > 0:
                assert code not in flow[day]
                flow[day][code] = (int(vol), int(foreign), int(inst), int(program))
        assert any(flow.values())
        del payload
    frames = b.rank_ic.stream(store, key, reader=partial(b.data.frame, bars=True))
    if peers:
        from .lead.reference import attach
        frames = attach(frames,root)
    save_panel(frames, root, flow)


def training_targets(a, quotes, seg, close, stops, taxes):
    """a is the 20 x N path of row ids. Labels only, never passed to predictors.
    Keep the historical B utility unchanged. Also measure executable net P&L
    with close-based stops and next-open liquidation. If still locked on the
    last day omit the unobserved P&L rather than peeking into the next year.
    """
    path = quotes[a]
    good = np.logical_and.accumulate(path[:, :, SEG] == seg, axis=0)
    basis = path[0, :, O]
    valid = good[0] & (basis > 0) & (basis <= 1.28*close)
    pv = path[:, :, O:L+1] / np.where(basis > 0, basis, 1)[None, :, None]
    pv[~good] = np.nan
    label = b.data.barrier(pv.transpose(1, 0, 2), .15, .07, HOLD)
    utility = np.where(label == 1, .15, np.where(label == 2, -.07,
                       np.clip(pv[-1, :, 1]-1, -.07, .15)))
    utility = np.where(label >= 0, utility+.5*np.minimum(utility, 0), np.nan)
    ret = np.full(len(seg), np.nan)
    pending = np.zeros_like(valid)
    alive = valid.copy()
    mark = np.ones(len(seg))
    for j, (op, cl, hi, lo) in enumerate(pv.transpose(0, 2, 1)):
        broken = alive & ~good[j]
        ret[broken] = mark[broken]*.7*(1-taxes[-1]-FEE-SLIP)
        alive &= good[j]
        locked = (hi == lo) & (hi < .72*mark)
        target = hi >= 1.15-1e-10
        price = np.where(pending, op, np.where(target, np.maximum(op, 1.15), cl))
        sell = alive & ~locked & (pending | target | (j == HOLD-1))
        ret[sell] = price[sell]*(1-SLIP)*(1-FEE-taxes[j])
        alive &= ~sell
        pending |= alive & ~locked & (cl <= 1-stops+1e-10)
        mark = cl
    return utility, ret/((1+SLIP)*(1+FEE))-1


def solve(gram, rhs):
    n = len(rhs)
    return np.linalg.solve(gram + np.eye(n)*(.03*np.trace(gram)/n), rhs)


class Panel:
    def __init__(self, root=None):
        self.root = root or folder()
        with np.load(self.root / 'order.npz', allow_pickle=False) as f:
            self.dates, self.sid, self.ptr = f['dates'].tolist(), f['sid'], f['ptr']
        self.year = np.array([int(d[:4]) for d in self.dates])
        self.tax = np.array([tax(d) for d in self.dates])
        self.lut = np.load(self.root / 'lut.npy', mmap_mode='r')
        self.tape = np.memmap(self.root / 'tape', dtype='f8', mode='r').reshape(-1, 7)
        self.x = np.load(self.root / 'x.npy', mmap_mode='r')
        self.n = len(self.sid)
        self.days = len(self.dates)
        self.t = np.repeat(np.arange(self.days, dtype='i4'), np.diff(self.ptr))
        self.stops = np.clip(2*self.x[:, 32], .04, .12)
        self.z = np.empty(self.x.shape, dtype='f4')
        self.breadth = np.zeros((self.days, 2))
        self.utility = np.full(self.n, np.nan)
        self.net = np.full(self.n, np.nan)
        self.base = np.full(self.n, np.nan)
        self.windows = {}
        self._prepare()

    def sl(self, t):
        return slice(self.ptr[t], self.ptr[t+1])

    def span(self, lo, hi):
        ts = np.flatnonzero((self.year >= lo) & (self.year <= hi))
        return int(ts[0]), int(ts[-1])

    def _prepare(self):
        for t in range(self.days):
            sl = self.sl(t)
            x = self.x[sl]
            if not len(x):
                continue
            self.breadth[t] = (x[:, [20, 21]] > 0).mean(0)
            self.z[sl] = b.score10.percentiles(x)
            if t + HOLD < self.days:
                k = self.sid[sl]
                here = self.tape[self.lut[t, k]]
                assert (here[:, SEG] > 0).all()
                path = self.lut[t+1:t+HOLD+1, k]
                self.utility[sl], self.net[sl] = training_targets(
                    path, self.tape, here[:, SEG], here[:, C], self.stops[sl],
                    self.tax[t+1:t+1+HOLD])
        self.allowed = self.breadth[:, 0] >= .5

    def design(self, t):
        a = self.z[self.sl(t)].astype(float)
        p, q = 2*self.breadth[t]-1
        return np.column_stack([a, a*a, a*a*a, a*p, a*q])

    def train_b(self, variants=False, decay=None, history_only=False, first=2019):
        """Sufficient statistics by signal year and maturity year.
        Train only on labels *fully matured* before January 1 of each test year.
        """
        history = {}
        for t in range(self.days-HOLD):
            end = self.year[t+HOLD]
            if end >= 2026:
                break
            sl = self.sl(t)
            y = self.utility[sl]
            valid = np.isfinite(y)
            if valid.sum() < 100:
                continue
            a = self.design(t)[valid]
            a -= a.mean(0)
            k = (self.year[t], end)
            if k not in history:
                history[k] = [np.zeros((250, 250)), np.zeros(250)]
            history[k][0] += a.T@a/len(a)
            history[k][1] += a.T@(y[valid]-y[valid].mean())/len(a)
        if history_only:
            return history
        self.windows = {'B': self.base}
        self.coefficients = {}
        if variants:
            for name in ['Y3', 'Y5', 'Y7', 'Y10', 'all', 'half3']:
                self.windows[name] = np.full(self.n, np.nan)
        if decay:
            for name in decay:
                self.windows[name] = np.full(self.n, np.nan)
        self.first = first
        for yr in range(first, 2027):
            def fit(name):
                start = (yr-int(name[1:]) if name.startswith('Y') else
                         2014 if name == 'B' else 2011)
                h, alpha = (3 if name == 'half3' else None), .03
                if decay and name in decay:
                    start, h, alpha = decay[name]
                terms = [(2**(-(yr-1-m)/h) if h else 1, g, v)
                         for (s, m), (g, v) in history.items() if s >= start and m < yr]
                gram, rhs = sum(w*g for w, g, v in terms), sum(w*v for w, g, v in terms)
                return np.linalg.solve(gram+alpha*np.trace(gram)/250*np.eye(250), rhs)
            weights = np.stack([fit(name) for name in self.windows], axis=1)
            for name, coef in zip(self.windows, weights.T):
                self.coefficients[yr, name] = coef
            for t in np.flatnonzero(self.year == yr):
                sl = self.sl(t)
                values = self.design(t)@weights
                for j, scores in enumerate(self.windows.values()):
                    scores[sl] = values[:, j]
        assert np.isfinite(self.base[self.year[self.t] >= first]).all()

    def top(self, scores, n=10, allowed=None, mask=None):
        result = [()] * self.days
        gate = self.allowed if allowed is None else allowed
        for t in np.flatnonzero(gate & (self.year >= self.first)):
            sl = self.sl(t)
            s = scores[sl]
            order = np.lexsort((-self.x[sl, 44], -s))
            order = order[np.isfinite(s[order])] + sl.start
            if mask is not None:
                order = order[mask[order]]
            result[t] = order[:n].tolist()
        return result


if __name__ == '__main__':
    try:
        peers = 'leader_industry' in sys.argv and Path('lead_public.json').is_file()
        restore('flow' in sys.argv or peers, prospect='prospect' in sys.argv, peers=peers)
    except Exception as exc:
        print('LAB_DATA_ERROR', type(exc).__name__, [t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
