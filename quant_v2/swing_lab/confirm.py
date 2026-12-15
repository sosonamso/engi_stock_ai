"""Post-hoc sensitivity checks. Never relabel an explored interval a holdout."""
import numpy as np

from .account import simulate, BASE, EXITS, Costs
from .evaluate import compare, emit, WINDOWS

HALVES = {'H'+str(h): (2011, h, .03) for h in [1, 2, 2.5, 3, 3.5, 4, 5, 7, 10]}
DECAY = {**HALVES, 'H3recent': (2014, 3, .03), 'H3low': (2011, 3, .015),
         'H3high': (2011, 3, .06), 'H3new': (2016, 3, .03)}


def rolling(db, specs, first=2019, sessions=252):
    lo, hi = db.span(first, 2026)
    starts = [t for t in range(lo, hi+2-sessions) if db.dates[t-1][:6] != db.dates[t][:6]]
    for k, (orders, rule, kw) in specs.items():
        outcomes = []
        for t in starts:
            r = simulate(db, orders, None, rule, span=(t, t+sessions-1), **kw)
            a = r.metrics()
            outcomes.append([a['total'], a['dd'], a['n'], a['win'], a['avg']])
        a = np.array(outcomes)
        if k == 'B':
            base = a.copy()
        emit('rolling', mode=k, sessions=sessions, n=len(a),
             quantiles=np.nanpercentile(a, [10, 50, 90], axis=0),
             positive=(a[:, 0] > 0).sum(), beat=(a[:, 0] > base[:, 0]).sum(),
             safer=(a[:, 1] > base[:, 1]).sum(), both=((a[:, 0] > base[:, 0]) & (a[:, 1] > base[:, 1])).sum(),
             sixty=(a[:, 3] >= 60).sum(), delta=np.percentile(a[:, 0]-base[:, 0], [10, 50, 90]))


def check_study(db):
    specs = {name: (db.top(scores), BASE, {}) for name, scores in db.windows.items()}
    for anchor in ['B', 'H3']:
        orders = specs[anchor][0]
        for code, gap in [('L0', 0.), ('L1', .01), ('L2', .02), ('L3', .03), ('L4', .04),
                          ('A05', lambda i: .5*db.x[i, 32]), ('A1', lambda i: db.x[i, 32])]:
            specs[anchor+'_'+code] = (orders, BASE, dict(limit=gap))
        for k in ['tp10', 'tp20']:
            specs[anchor+'_L3_'+k] = (orders, EXITS[k], dict(limit=.03))
        for n in [6, 8, 12]:
            specs[anchor+'_n'+str(n)] = (db.top(db.windows[anchor], n=n), BASE, dict(slots=n))
    compare(db, specs)
    focused = {k: specs[k] for k in ('B', 'H2', 'H3', 'H4', 'H3recent', 'B_L3', 'H3_L3',
                                      'B_L3_tp10', 'H3_L3_tp10', 'H3_n8')}
    rolling(db, focused)
    rolling(db, focused, sessions=504)
    for w in ['main', 'full']:
        for k, (orders, rule, kw) in focused.items():
            r = simulate(db, orders, WINDOWS[w], rule, Costs(slip=.002, through=.002), **kw)
            emit('combined', period=w, mode=k, **r.metrics())
