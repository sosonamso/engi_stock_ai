"""Position labels and a fixed-quantity opening auction protocol.

The stop uses the opening reference, not the execution-cost-adjusted value.
A bar with both barriers touched is a loss unless its open resolves order.
"""
from dataclasses import dataclass, fields
import numpy as np

from ..data import SEG, O, C, H, L, RAW, FEE

NONE, HIT, STOP, TIME, BROKEN = range(5)


@dataclass(frozen=True)
class Rules:
    stop: float = .04
    gain: float = .08
    reclaim: bool = True
    days: int = 10
    cap: float = .03
    slip: float = .001
    through: float = .001
    cut: float = .30
    close_stop: bool = False
    best_order: bool = False
    lag: int = 1
    extra_stop: float = 0.
    require_peak: bool = False  # strict crossing rather than reclaim
    worst_bar: bool = False
    order: str = 'open'
    favorable_entry: bool = False
    discount: float = .02

    @property
    def maturity(self):
        return self.days+self.lag-1


PRIMARY = Rules()


@dataclass(frozen=True)
class Outcomes:
    mature: np.ndarray  # complete follow-up for every event, even if no fill
    fill: np.ndarray
    reason: np.ndarray
    end: np.ndarray
    target: np.ndarray
    net: np.ndarray
    tie: np.ndarray
    gap: np.ndarray
    lock: np.ndarray
    days: np.ndarray

    @property
    def hit(self):
        return self.reason == HIT

    @property
    def loss(self):
        return (self.reason == STOP) | (self.reason == BROKEN)

    def subset(self, ii):
        return Outcomes(*(getattr(self, f.name)[ii] for f in fields(self)))


def play(db, e, rule=PRIMARY, *, support=None):
    assert 0 < rule.stop < 1 and rule.days >= 1 and rule.lag >= 1 and rule.gain >= 0
    t, k, n = e.t, e.sid, len(e)
    mature = t+rule.maturity < db.days
    first = t+rule.lag
    start = db.tape[db.lut[t, k]]
    bar = db.tape[db.lut[np.minimum(first, db.days-1), k]]
    entry = bar[:, O]
    safe = np.where(entry > 0, entry, 1.)
    limit = start[:, C]*(1+rule.cap)
    adj = start[:, RAW]/start[:, O]
    fill = (mature & (entry > 0) & (entry <= limit) & (bar[:, RAW] <= limit*adj)
            & (bar[:, SEG] == start[:, SEG]) &
            np.isclose(bar[:, RAW]/safe, adj, rtol=1e-6, atol=0))
    for s in range(1, rule.lag):
        fill &= db.tape[db.lut[np.minimum(t+s, db.days-1), k], SEG] == start[:, SEG]
    late = np.zeros(n,bool)
    if rule.order == 'limit':
        # Buy at the better opening print or on a sufficient intraday cross.
        # This limit replaces the opening auction cap.
        assert 0 < rule.discount < .10
        bid = start[:, C]*(1-rule.discount)
        late = entry>bid
        fill &= (~late | (bar[:,L]<=bid*(1-rule.through)))
        safe = np.where(late,bid,safe)
    elif rule.order == 'trigger':
        trigger = start[:,H]*1.001
        late = entry < trigger
        fill &= (trigger<=limit) & (~late | (bar[:,H]>=trigger*(1+rule.through)))
        safe = np.where(late,trigger,safe)
    elif rule.order != 'open':
        raise ValueError('unknown order')
    target = np.full(n, 1.+rule.gain)
    if rule.reclaim:
        target = np.maximum(target, e.peak*(1.001 if rule.require_peak else 1.)/safe)
    stop = 1-rule.stop
    if support is not None:
        # A support price fixed at T is translated to a clipped loss band
        # at the fill. This must not change which opening orders are filled.
        if support.shape != (n,) or not np.isfinite(support).all():
            raise ValueError('support')
        stop = np.clip(support/safe,.94,.98)
    alive = fill.copy()
    result = np.zeros(n, 'i1')
    end = np.full(n, -1, int)
    net = np.full(n, np.nan)
    pending, broken, conflict, gap, lock = (np.zeros(n, bool) for _ in range(5))
    mark = start[:, C]/safe
    for d in range(rule.days):
        today = np.minimum(first+d, db.days-1)
        a = db.tape[db.lut[today, k]]
        op, cl, hi, lo = a[:, O:L+1].T/safe
        if d==0 and rule.order!='open':
            # The original opening print was before the late fill.
            op = np.where(late,1.,op)
            if rule.order=='limit' and not rule.favorable_entry:
                hi = np.where(late,np.maximum(1.,cl),hi)
            if rule.order=='trigger' and rule.favorable_entry:
                lo = np.where(late,np.minimum(1.,cl),lo)
        broken |= alive & (a[:, SEG] != start[:, SEG])
        down = np.where(db.year[today] <= 2015, .86, .72)
        locked = alive & ~broken & (hi == lo) & (hi < mark*down)
        lock |= locked
        live = alive & ~broken & ~locked
        # At the auction, any prior sell instruction wins. A stop crossed
        # overnight executes at the open, including all adverse gap.
        at_stop = live & (pending | ((not rule.close_stop) & (op <= stop+1e-10)))
        at_goal = live & ~at_stop & (op >= target-1e-10)
        inside = live & ~at_stop & ~at_goal
        upper = inside & (hi >= target*(1+rule.through)-1e-10)
        lower = inside & (not rule.close_stop) & (lo <= stop+1e-10)
        conflict |= upper & lower
        good = at_goal | (upper & (~lower | rule.best_order))
        bad = at_stop | (lower & ~good)
        gap |= at_stop & (op < stop-1.e-10)
        sale = np.where(at_stop | at_goal, op, np.where(good, target, lo if rule.worst_bar else stop))
        sale = np.where(bad, sale*(1-rule.extra_stop), sale)
        result[good], result[bad] = HIT, STOP
        deadline = alive & ~(good | bad) & (d == rule.days-1)
        stale = deadline & (locked | broken)
        result[deadline] = TIME
        result[stale] = BROKEN
        mark = np.where(alive & ~broken, cl, mark)
        sale = np.where(stale, mark*(1-rule.cut), np.where(deadline, cl, sale))
        sold = good | bad | deadline
        net[sold] = (sale[sold]*(1-rule.slip)*(1-FEE-db.tax[today[sold]]) /
                     ((1+rule.slip)*(1+FEE))-1.)
        end[sold] = today[sold]
        alive &= ~sold
        pending |= alive & ~broken & ((rule.close_stop & (cl <= stop+1.e-10)) | locked)
    assert not alive.any() and np.array_equal(fill, np.isfinite(net))
    assert np.array_equal(fill, result != NONE)
    return Outcomes(mature, fill, result, end, target, net, conflict, gap, lock,
                    np.where(fill, end-first+1, 0))
