"""Replay the three existing models, keeping all identifiers inside the runner."""
import numpy as np

from ..head_to_head import FRESH
from ..network import SEEDS
from ..shortlist import prepare, make_tables, train_years
from ..universe import train_universe
from ..four_windows import replay_forward
from .rules import from_scores, policies


def fit(db, fresh=False):
    top = prepare(db)
    stocks, daily = make_tables(db, top)
    seeds = FRESH if fresh else SEEDS
    ix = db.year[daily.t] >= 2019
    ts = daily.t[ix]
    assert np.array_equal(ts, stocks.t[::10][ix])
    market = {}
    for name in ('mlp', 'lstm'):
        p, _, _ = train_universe(db, stocks, name, None, 'market', first=2019, initial=seeds)
        assert np.isfinite(p.reshape(-1, 10)[ix]).all()
        market[name] = dict(zip(ts, p.reshape(-1, 10)[ix], strict=True))
    out, _, _ = train_years(db, stocks, ('lstm',), seeds=seeds)
    pred = out['lstm'].reshape(-1, 10, 4)[ix]
    assert np.isfinite(pred).all()
    edge = dict(zip(ts, pred, strict=True))
    days = [None]*db.days
    for t in ts:
        days[t] = from_scores(top[t], db.x[top[t], 32], market['mlp'][t], market['lstm'][t], edge[t])
    specs = policies(days)
    deployed = {('base' if k == 'B' else k): (specs[k].orders, specs[k].cap)
                for k in ('B', 'trim', 'mlp', 'lstm', 'edge')}
    for years in [(2019, 2026), (2022, 2026)]:
        replay_forward(db, top, deployed, market, edge, years)
    return days, specs
