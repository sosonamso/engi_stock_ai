"""Daily causal portfolio simulator. One entry and all its exits count as ONE trade."""
from dataclasses import dataclass
from datetime import date
import math

import numpy as np

from .data import SEG, O, C, H, L, RAW, HOLD, SLIP, FEE


@dataclass(frozen=True)
class Rule:
    # Cumulative fraction of the ORIGINAL position sold at each level.
    levels: tuple = ((1.15, 1.),)
    trail: str = ''
    arm: float = 1.15
    stop_factor: float = 1.
    stale: int = 0


BASE = Rule()
EXITS = {
    'B': BASE,
    'half30': Rule(((1.15, .5), (1.30, 1.))),
    'halfBE': Rule(((1.15, .5), (1.30, 1.)), 'BE'),
    'thirds': Rule(((1.10, 1/3), (1.20, 2/3), (1.30, 1.))),
    'trail5': Rule((), '5pct'),
    'trailMA': Rule((), 'MA5'),
    'trailATR': Rule((), 'ATR'),
    'halfMA': Rule(((1.15, .5),), 'MA5'),
    'halfATR': Rule(((1.15, .5),), 'ATR'),
    'lock8': Rule(BASE.levels, 'BE', 1.08),
    'lock10': Rule(BASE.levels, 'BE', 1.10),
    'tight': Rule(stop_factor=.75),
    'stale5': Rule(stale=5),
    'stale10': Rule(stale=10),
    'tp10': Rule(((1.10, 1.),)),
    'tp20': Rule(((1.20, 1.),)),
    'tp30': Rule(((1.30, 1.),)),
}


@dataclass(frozen=True)
class Costs:
    slip: float = SLIP
    cut: float = .3
    lag: int = 1
    through: float = 0.


STANDARD = Costs()
STRESSES = {'cost': Costs(slip=.002), 'lag': Costs(lag=2),
            'break': Costs(cut=1.), 'fill': Costs(through=.002)}


@dataclass
class Trade:
    ix: int
    day: int
    end: int
    qty: int
    cost: float
    proceeds: float
    peak: float
    reason: str

    @property
    def pnl(self):
        return self.proceeds/self.cost - 1


class Lot:
    def __init__(self, db, ix, t, bar, qty, rule, costs):
        self.db, self.ix, self.t, self.rule, self.costs = db, ix, t, rule, costs
        self.k, self.seg, self.basis, self.raw = db.sid[ix], bar[SEG], bar[O], bar[RAW]
        self.qty = self.left = qty
        self.cost = qty*(self.raw*(1+costs.slip)*(1+FEE))
        self.late = False
        self.proceeds = 0.
        self.stop = 1 - db.stops[ix]*rule.stop_factor
        self.mark = self.peak = 1.
        self.pending, self.broken, self.stage = '', False, 0

    def sell(self, n, price, t, broken=False):
        assert 0 <= n <= self.left
        fees = FEE+self.db.tax[t]
        multiplier = 1-fees-self.costs.slip if broken else (1-self.costs.slip)*(1-fees)
        self.left -= n
        self.proceeds += n*self.raw*price*multiplier

    def exit_condition(self, t, price, age):
        rule = self.rule
        if price <= self.stop+1e-10:
            return 'stop'
        if rule.stale == age and price <= 1.:
            return 'stale'
        if rule.trail and self.peak >= rule.arm-1e-10:
            if rule.trail == 'BE':
                # Breakeven on quoted price; costs/gaps can still cause a net loss.
                line = 1.
            elif rule.trail == '5pct':
                line = self.peak*.95
            elif rule.trail == 'ATR':
                line = self.peak*(1.-self.db.stops[self.ix])
            elif rule.trail == 'MA5':
                line = self.db.tape[self.db.lut[t-4:t+1, self.k], C].mean()/self.basis
            else:
                raise ValueError('trail')
            if price <= line+1e-10:
                return 'trail'
        return ''

    def update(self, t, last):
        bar = self.db.tape[self.db.lut[t, self.k]]
        age = t-self.t+1
        self.broken |= bar[SEG] != self.seg
        reason = ''
        if self.broken:
            if age >= HOLD or last:
                self.sell(self.left, self.mark*(1-self.costs.cut), t, True)
                reason = 'break'
        else:
            op, cl, hi, lo = bar[O:L+1]/self.basis
            # For an intraday limit fill we cannot know whether the high
            # occurred before it. Do not count the old high or opening print.
            if age == 1 and self.late:
                op, hi = 1., cl
            if not (hi == lo and hi < .72*self.mark and not last):
                if self.pending:
                    self.sell(self.left, op, t)
                    reason = self.pending
                else:
                    self.peak = max(self.peak, hi)
                    while self.stage < len(self.rule.levels):
                        level, portion = self.rule.levels[self.stage]
                        if max(op, hi/(1+self.costs.through)) < level-1e-10:
                            break
                        target = math.floor(self.qty*portion)
                        self.sell(target-(self.qty-self.left), max(op, level), t)
                        self.stage += 1
                    if not self.left:
                        reason = 'target'
                    elif age >= HOLD or last:
                        self.sell(self.left, cl, t)
                        reason = 'time' if age >= HOLD else 'end'
                    else:
                        self.pending = self.exit_condition(t, cl, age)
            self.mark = cl
        if self.left == 0:
            assert reason
            return Trade(self.ix, self.t, t, self.qty, self.cost, self.proceeds, self.peak, reason)
        return None


@dataclass
class Result:
    nav: np.ndarray
    exposure: np.ndarray
    trades: list
    t0: int
    last: int
    length: float
    offered: int = 0
    late: int = 0

    def series(self):
        return self.nav[1:]/self.nav[:-1]-1

    def block_stats(self):
        """Daily sums at entry. Counts, wins, profit, loss magnitude."""
        by_day = np.zeros((self.last-self.t0+1, 4))
        for trade in self.trades:
            r = trade.pnl
            by_day[trade.day-self.t0] += (1, int(r > 0), max(0., r), max(0., -r))
        return by_day

    def metrics(self):
        ret = self.series()
        a = np.array([100*x.pnl for x in self.trades])
        win, loss = a[a > 0], -a[a <= 0]
        gp, gl = win.sum(), loss.sum()
        gain = win.mean() if len(win) else np.nan
        pain = loss.mean() if len(loss) else np.nan
        streak = longest = 0
        for r in a:
            streak = streak+1 if r < 0 else 0
            longest = max(longest, streak)
        wealth = self.nav[-1]/self.nav[0]
        return dict(offered=self.offered, latefill=self.late, total=100*(wealth-1), cagr=100*(wealth**(1/self.length)-1),
                    dd=100*(self.nav/np.maximum.accumulate(self.nav)-1).min(),
                    sharpe=np.sqrt(252)*ret.mean()/ret.std() if ret.std() else np.nan,
                    n=len(a), win=100*len(win)/len(a) if len(a) else np.nan,
                    avg=a.mean() if len(a) else np.nan, gain=gain, loss=pain,
                    ratio=gain/pain if pain > 0 else np.nan, pf=gp/gl if gl else np.nan,
                    median=np.median(a) if len(a) else np.nan,
                    tail=np.sort(a)[:math.ceil(.05*len(a))].mean() if len(a) else np.nan,
                    worst=a.min() if len(a) else np.nan, streak=longest,
                    exposure=100*self.exposure.mean(), worstday=100*ret.min(),
                    days=np.mean([r.end-r.day+1 for r in self.trades]) if len(a) else np.nan,
                    **{r: sum(1 for u in self.trades if u.reason == r) for r in
                       ['target', 'stop', 'trail', 'stale', 'time', 'break', 'end']})


def simulate(db, orders, years, rule=BASE, costs=STANDARD, slots=10, unit=None, limit=None, span=None, risk_budget=None, capital=100_000_000.):
    start, end = db.span(*years) if span is None else span
    cash = float(capital)
    nav = [cash]
    offered = late = 0
    positions, trades, busy = {}, [], []
    for t in range(start, end+1):
        if t-start >= costs.lag and len(positions) < slots:
            s = t-costs.lag
            available = cash/(slots-len(positions))
            reserved = 0
            for ix in orders[s]:
                if len(positions)+reserved >= slots:
                    break
                assert db.t[ix] == s
                k = db.sid[ix]
                if k in positions:
                    continue
                p = db.tape[db.lut[t, k]]
                prior = db.tape[db.lut[t-1, k]]
                if (not p[SEG] or p[SEG] != prior[SEG] or
                        p[SEG] != db.tape[db.lut[s, k], SEG] or not 0 < p[O] <= 1.28*prior[C]):
                    continue
                # Orders are committed by rank before seeing any intraday low.
                # Each unfilled bid still occupies its slot that day.
                offered += 1
                intraday = False
                cap = p[RAW]
                if limit is not None:
                    gap = limit(ix) if callable(limit) else limit
                    bid = db.tape[db.lut[s, k], C]*(1-gap)
                    if p[O] > bid and p[L] > bid*(1-costs.through):
                        reserved += 1
                        continue
                    cap = bid*p[RAW]/p[O]
                    if p[O] > bid:
                        intraday = True
                        p = p.copy()
                        p[RAW], p[O] = cap, bid
                fraction = unit(ix) if callable(unit) else (unit or 1/slots)
                if risk_budget is not None:
                    fraction = min(fraction, risk_budget/db.stops[ix])
                size = min(fraction*nav[-1], available)
                qty = math.floor(min(size, cash)/(cap*(1+costs.slip)*(1+FEE)))
                if qty <= 0:
                    continue
                exit_rule = rule(ix) if callable(rule) else rule
                lot = Lot(db, ix, t, p, qty, exit_rule, costs)
                lot.late = intraday
                late += intraday
                cash -= lot.cost
                positions[k] = lot
        assert len(positions) <= slots and cash >= -.01
        busy.append(1-cash/nav[-1])
        for k, lot in list(positions.items()):
            old = lot.proceeds
            done = lot.update(t, t == end)
            cash += lot.proceeds-old
            if done:
                trades.append(done)
                del positions[k]
        nav.append(cash+sum(u.raw*u.left*u.mark for u in positions.values()))
    assert not positions
    assert abs(nav[-1]-nav[0]-sum(x.proceeds-x.cost for x in trades)) < .1
    duration = (date.fromisoformat(db.dates[end])-date.fromisoformat(db.dates[start])).days/365.25
    return Result(np.array(nav), np.array(busy), trades, start, end, duration, offered, late)


def matched(db, reference, rule):
    """Same entries, sizes and horizon, no capital reuse. Not a portfolio return."""
    pnl = []
    for trade in reference.trades:
        t, ix = trade.day, trade.ix
        p = db.tape[db.lut[t, db.sid[ix]]]
        lot = Lot(db, ix, t, p, trade.qty, rule, STANDARD)
        while t <= reference.last:
            done = lot.update(t, t == reference.last)
            if done:
                pnl.append(done.pnl)
                break
            t += 1
    assert len(pnl) == len(reference.trades)
    return np.array(pnl)
