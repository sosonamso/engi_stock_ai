"""Construct tickets from frozen pre-open fields, without reading any outcomes."""
from dataclasses import dataclass
import numpy as np

import four
from ..rebuild.book import Strategy


@dataclass
class Day:
    base: list
    low: list
    edge: list
    mix: list
    refill: list
    voted: list
    ev: dict
    m: bool
    l: bool
    independent: bool
    same: bool

    @property
    def state(self):
        return ('both' if self.l else 'mlp') if self.m else ('lstm' if self.l else 'none')


def decide(top, atr, out):
    """Mirror four.choose; EV rankings are computed on all ten first."""
    hot, plans = four.choose(top, atr, out, True)
    low = [j for j in top if j not in hot]
    edge = plans['edge']
    ev = dict(zip(top, out['ev'], strict=True))
    mix = [j for j in edge if j in low]
    refill = sorted(low, key=lambda j: -ev[j])[:5]
    assert 3 <= len(mix) <= 5 and mix == refill[:len(mix)]
    m, l = bool(plans['mlp']), bool(plans['lstm'])
    scores = np.stack([out['mlp'], out['lstm']])
    ok = scores >= four.GATE
    both = ok.all(0)
    keep = np.array([j in low for j in top])
    voted = [j for j, v in zip(top, both & keep) if v]
    # Diagnostic only. Neither condition changes the daily activation.
    independent = bool(ok[:, keep].any(1).all())
    same = bool(both.any())
    return Day(top, low, edge, mix, refill, voted, ev, m, l, independent, same)


def from_scores(top, atr, mlp, lstm, pred):
    """Translate raw forecasts into the exact shape used by the pre-open screen."""
    upside = pred[:, 0]*pred[:, 1]
    downside = (1-pred[:, 0])*pred[:, 2]
    return decide(top, atr, dict(mlp=mlp, lstm=lstm, ev=upside-downside,
                                  upside=upside, downside=downside))


def policies(days):
    names = ['B', 'low8', 'mlp', 'lstm', 'edge', 'both8', 'joint', 'equalB',
             'jointB', 'both5', 'fill5', 'allMix']
    plans = {k: [[] for _ in days] for k in names}
    hot, boosted = set(), set()
    for t, d in enumerate(days):
        if d is None:
            continue
        plans['B'][t] = d.base
        plans['low8'][t] = d.low
        plans['edge'][t] = d.edge
        plans['allMix'][t] = d.mix
        hot.update(set(d.base)-set(d.low))
        if d.m:
            plans['mlp'][t] = d.low
        if d.l:
            plans['lstm'][t] = d.low
        if d.m and d.l:
            plans['both8'][t] = d.low
            plans['joint'][t] = d.mix
            plans['equalB'][t] = d.low[:len(d.mix)]
            plans['jointB'][t] = [i for i in d.low if i in d.mix]
            plans['both5'][t] = d.edge
            plans['fill5'][t] = d.refill
            boosted.update(d.low)
    # IDs represent candidate-days, not permanent stock IDs.
    seen = [j for row in plans['B'] for j in row]
    if len(set(seen)) != len(seen):
        raise ValueError('candidate ids must be unique across signals')
    specs = {k: Strategy(rows) for k, rows in plans.items()}
    specs['trim'] = Strategy(plans['B'], lambda j: .05 if j in hot else .10)
    specs['boost'] = Strategy(plans['B'], lambda j: .10 if j in boosted else .05)
    specs['flat5'] = Strategy(plans['B'], .05)
    specs['flat6'] = Strategy(plans['B'], .06)
    return specs
