"""Secondary experiment: remove market-wide realized returns from the training loss.

Use identical examples, target heads and input information for the linear and
neural models. Also try the production polynomial design on those same examples.
"""
import numpy as np

from .account import BASE
from .data import solve
from .diagnostics import calendar, spearman, summarize
from .evaluate import emit, compare, WINDOWS
from .network import Network, SEEDS, standardize

TASKS = ('barrier', 'payout', 'net', 'win')


def center(x, per_day):
    a = x.reshape(-1, per_day, x.shape[1])
    return (a-a.mean(1, keepdims=True)).reshape(x.shape)


def targets(db, sample, per_day):
    realized = db.net[sample]
    y = np.column_stack([10*db.utility[sample], 10*(realized+.5*np.minimum(realized, 0)),
                         10*realized, 2.*(realized > 0)])
    return center(y, per_day).astype('f4')


def learn(db, year, per_day=128, shift=0, individual=False):
    ids = []
    rng = np.random.default_rng(year+841+shift)
    for t in np.flatnonzero((db.year >= 2014) & (db.year < year)):
        if t+20 >= db.days or db.year[t+20] >= year:
            continue
        sl = db.sl(t)
        valid = np.isfinite(db.net[sl]) & np.isfinite(db.utility[sl])
        pool = np.flatnonzero(valid)+sl.start
        if len(pool) < 100:
            continue
        ids.append(rng.choice(pool, per_day, replace=len(pool) < per_day))
    ii = np.concatenate(ids)
    test = np.flatnonzero(db.year[db.t] == year)
    assert db.t[ii].max()+20 < db.t[test].min()
    y = targets(db, ii, per_day)

    def x(v):
        return np.column_stack([db.z[v], 2*db.breadth[db.t[v]]-1]).astype('f4')

    def design(v):
        z = db.z[v].astype(float)
        br = 2*db.breadth[db.t[v]]-1
        return np.column_stack([z, z*z, z*z*z, z*br[:, :1], z*br[:, 1:]])

    a = center(x(ii).astype(float), per_day)
    pred = {'direct': x(test)@solve(a.T@a, a.T@y)}
    gram = np.zeros((250, 250))
    rhs = np.zeros((250, 4))
    for j in range(0, len(ii), 128*per_day):
        sl = slice(j, j+128*per_day)
        a = center(design(ii[sl]), per_day)
        gram += a.T@a
        rhs += a.T@y[sl]
    coef = solve(gram, rhs)
    pred['poly'] = np.vstack([design(test[i:i+8192])@coef for i in range(0, len(test), 8192)])
    features, future = standardize(x(ii), x(test))
    members = []
    for seed in SEEDS:
        m = Network(52, (64, 32, 16), seed)
        losses = []
        # Center both scores and labels per signal day. Each batch contains
        # eight entire training dates, never partially shuffled cross sections.
        for epoch in range(8):
            order = m.rng.permutation(len(ids))
            errors = []
            for j in range(0, len(order), 8):
                k = (order[j:j+8, None]*per_day+np.arange(per_day)).ravel()
                out, cache = m.forward(features[k], training=True)
                err = center(out, per_day)-y[k]
                errors.append(np.mean(err**2))
                # Projection on the centered subspace is symmetric and idempotent.
                m.update(m.backward(cache, 2*center(err, per_day)/err.size),
                         .002 if epoch < 6 else .0007)
            losses.append(np.mean(errors))
        pred_test = np.vstack([m.forward(future[i:i+4096])[0] for i in range(0, len(test), 4096)])
        members.append(pred_test)
        if individual:
            pred[str(seed)] = pred_test
        emit('loss', year=year, shift=shift, seed=seed, train=len(ii), test=len(test),
             last=db.dates[db.t[ii].max()+20], losses=losses)
    pred['crossNN'] = np.mean(members, axis=0)
    return test, pred


def relative(db):
    pred = {k: np.full((db.n, 4), np.nan, 'f4') for k in ['direct', 'poly', 'crossNN']}
    for year in range(2019, 2027):
        idx, models = learn(db, year)
        for k, v in models.items():
            assert np.isfinite(v).all()
            pred[k][idx] = v
    specs = {'B': (db.top(db.base), BASE, {})}
    ref = calendar(db, db.base)
    for j, task in enumerate(TASKS):
        data = np.full((db.days, 4), np.nan)
        for k, arr in pred.items():
            name = k+'_'+task
            specs[name] = (db.top(arr[:, j]), BASE, {})
            if k == 'crossNN':
                specs[name+'_mix'] = (db.top(.8*ref+.2*calendar(db, arr[:, j])), BASE, {})
        for t in np.flatnonzero(db.allowed & (db.year >= 2019)):
            sl = db.sl(t)
            y = db.net[sl]
            good = np.isfinite(y)
            if good.sum() > 1:
                data[t] = [spearman(y[good], s[sl][good]) for s in
                           (db.base, *(a[:, j] for a in pred.values()))]
        for w in ('full', 'early', 'main', 'pre', '2026'):
            t0, t1 = db.span(*WINDOWS[w])
            a = data[t0:t1+1].T
            emit('rank', mode=task, period=w, B=summarize(a[0]), linear=summarize(a[1]),
                 poly=summarize(a[2]), nn=summarize(a[3]), vsPoly=summarize(a[3]-a[2]),
                 vsB=summarize(a[3]-a[0]))
    compare(db, specs)
