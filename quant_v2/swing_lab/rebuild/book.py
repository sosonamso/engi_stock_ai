"""Cash-only policy replay. A close decision becomes executable at the next opening.
Standard mode deliberately mirrors the existing B reference simulator. Strict
mode instead commits quantity, price ceiling and the slot at the prior close.
"""
from dataclasses import dataclass
from datetime import date
import math
import numpy as np

from ..account import BASE, Lot, Result, STANDARD, Costs
from ..data import SEG, O, C, H, L, RAW, FEE, HOLD


@dataclass(frozen=True)
class Strategy:
    orders: list
    cap: object = .10
    policy: object = None
    rule: object = BASE
    slots: int = 10
    daily: int = 10


@dataclass(frozen=True)
class Execution:
    costs: Costs = STANDARD
    ceiling: float = 0.
    # Only a fraction of trailing average traded value may be ordered.
    participation: float = 0.
    mature: bool = False
    close: bool = False


TESTS = {
    'std': Execution(),
    'cost': Execution(Costs(slip=.002, through=.002)),
    'lag': Execution(Costs(lag=2)),
    'break': Execution(Costs(cut=1.)),
    'hard': Execution(Costs(slip=.002, lag=2, through=.002, cut=1.)),
    'strict': Execution(Costs(slip=.001, through=.001), .05, .005),
    'closing': Execution(Costs(slip=.001, through=.001), .05, .005, close=True),
    'capped': Execution(Costs(slip=.002, through=.002, cut=1.), .05, .005),
    'fixed': Execution(STANDARD, .05),
    'through': Execution(Costs(through=.002)),
    'mature': Execution(mature=True)
}


class Holding(Lot):
    def exit_condition(self, t, price, age):
        reason = super().exit_condition(t, price, age)
        if reason or self.reassess is None:
            return reason
        return self.reassess(self, t, price, age)


def replay(db, strategy, span, execution=TESTS['std'], capital=1e8, *, skip=None):
    start, end = span
    cash, nav = float(capital), [float(capital)]
    trades, busy, held = [], [], {}
    costs, ceiling = execution.costs, execution.ceiling
    offered = 0
    if execution.close and not ceiling:
        raise ValueError('closing orders require a fixed quantity and ceiling')
    assert strategy.slots>0 and costs.lag>=1 and 0<=ceiling<.28
    for t in range(start, end+1):
        s = t-costs.lag
        places = strategy.slots-len(held)
        if (s>=start and places and (not execution.mature or t+HOLD-1<=end)
                and (skip is None or not skip[s])):
            available = cash/places
            committed = 0
            for ix in strategy.orders[s]:
                if committed >= min(places, strategy.daily):
                    break
                assert db.t[ix]==s
                k = db.sid[ix]
                if k in held:
                    continue
                then = db.tape[db.lut[s,k]]
                cap = strategy.cap(ix) if callable(strategy.cap) else strategy.cap
                assert 0<=cap<=1
                size = min(cap*nav[-1],available,cash)
                if execution.participation:
                    size = min(size,math.expm1(db.x[ix,44])*execution.participation)
                if ceiling:
                    # Signal-day raw closing price via its adjustment factor.
                    limit = then[C]*(1+ceiling)
                    raw_limit = limit*then[RAW]/then[O]
                    qty = math.floor(size/(raw_limit*(1+costs.slip)*(1+FEE)))
                    if qty<1:
                        continue
                    # Reserve the name and the slot even without a fill.
                    offered += 1
                    committed += 1
                p = db.tape[db.lut[t,k]]
                prior = db.tape[db.lut[t-1,k]]
                if (not p[SEG] or p[SEG]!=prior[SEG] or p[SEG]!=then[SEG]
                        or not 0 < p[O] <= 1.28*prior[C]):
                    continue
                if ceiling:
                    if execution.close:
                        # The signal-day order is for the next closing auction.
                        # No sale at a high that preceded that close is allowed.
                        p=p.copy()
                        p[RAW]*=p[C]/p[O]
                        p[O]=p[C]
                    # Skip adjustment events and price-locked opens under stress.
                    if (not math.isclose(p[RAW]/p[O],then[RAW]/then[O],rel_tol=1e-6)
                            or p[RAW]>raw_limit or p[O]>limit
                            or p[O]>=1.28*prior[C]):
                        continue
                else:
                    offered += 1
                    qty = math.floor(size/(p[RAW]*(1+costs.slip)*(1+FEE)))
                    if qty<1:
                        continue
                    committed += 1
                rule = strategy.rule(ix) if callable(strategy.rule) else strategy.rule
                lot = Holding(db,ix,t,p,qty,rule,costs)
                lot.late = execution.close
                lot.reassess = strategy.policy
                assert lot.cost <= size+.01
                cash -= lot.cost
                held[k] = lot
        assert len(held)<=strategy.slots and cash>=-.01
        busy.append(1-cash/nav[-1])
        for k,lot in list(held.items()):
            old = lot.proceeds
            done = lot.update(t, t==end)
            cash += lot.proceeds-old
            if done:
                trades.append(done)
                del held[k]
        nav.append(cash+sum(u.raw*u.left*u.mark for u in held.values()))
    assert not held
    assert abs(nav[-1]-nav[0]-sum(x.proceeds-x.cost for x in trades)) < .1
    duration = (date.fromisoformat(db.dates[end])-date.fromisoformat(db.dates[start])).days/365.25
    return Result(np.array(nav), np.array(busy), trades, start, end, duration, offered)


def record(result):
    a=result.metrics()
    a['entryDays']=len({tr.day for tr in result.trades})
    a['rotate']=sum(t.reason=='rotate' for t in result.trades)
    a['reduce']=sum(t.reason=='reduce' for t in result.trades)
    a['turn']=sum(t.cost/result.nav[t.day-result.t0] for t in result.trades)/result.length
    return a
