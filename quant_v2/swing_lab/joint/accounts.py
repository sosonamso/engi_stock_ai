"""Prespecified head-to-head accounts and paired path uncertainty."""
import numpy as np

from ..account import simulate
from ..evaluate import emit
from ..four_windows import windows, stats
from ..rebuild.book import TESTS, replay, record
from ..rebuild.robustness import window_rows
from ..rebuild.settlement import reconcile
from ..rebuild.validation import circular_sum, monthly
from ..stages import check_b

MAIN = dict(main=(2022, 2026), full=(2019, 2026), late=(2024, 2026))
PERIODS = dict(**MAIN, early=(2019, 2021), pre=(2022, 2025),
               **{str(y): (y, y) for y in range(2019, 2027)})
PAIRS = [('joint', 'equalB'), ('joint', 'both8'), ('joint', 'B'),
         ('joint', 'jointB'), ('joint', 'both5'), ('joint', 'fill5'),
         ('joint', 'allMix'), ('both8', 'low8'), ('both8', 'B'),
         ('boost', 'B'), ('boost', 'trim'), ('boost', 'flat5'), ('boost', 'flat6')]
FIELDS = 'cagr dd total n win avg gain loss ratio pf sharpe exposure worstday tail target stop end entryDays turn'.split()
CHECKS = {
    False: {'mlp':(159, 13.4142468), 'lstm':(163, 15.7069360),
            'both8':(133, 11.9307994), 'edge':(546, 16.2866173)},
    True: {'mlp':(155, 14.6593157), 'lstm':(154, 13.5026839), 'both8':(144, 13.9064602)}
}


def effects(returns, years, names, pairs, block, reps=12000):
    """Pairs drawn synchronously so shared holdings/dates stay together."""
    vs = np.array([[names.index(i), names.index(j)] for i, j in pairs])
    def changes(annual):
        return annual[..., vs[:, 0]] - annual[..., vs[:, 1]]
    point = changes(100*np.expm1(returns.sum(0)/years))
    draws = circular_sum(returns, block, reps, 20261216+block+len(returns))
    delta = changes(100*np.expm1(draws/years))
    sd = np.std(delta, axis=0, ddof=1)
    largest = np.max(np.abs(delta-point)/np.where(sd>1.e-9, sd, np.inf), axis=1)
    margin = np.quantile(largest, .95)*sd
    return [dict(mode=i, control=j, diff=point[k],
                 simultaneous=[point[k]-margin[k], point[k]+margin[k]],
                 interval=np.percentile(delta[:, k], [2.5, 97.5]))
            for k, (i, j) in enumerate(pairs)]


def distribution(result, reps=12000):
    x = result.block_stats()
    sample = circular_sum(x, 20, reps, 871+len(x))
    count, won, gp, gl = sample[sample[:, 0]>0].T
    return dict(win95=np.percentile(100*won/count, [2.5, 97.5]),
                avg95=np.percentile(100*(gp-gl)/count, [2.5, 97.5]),
                blocks=(np.add.reduceat(x[:, 0], np.arange(0, len(x), 20))>0).sum(),
                deep=sum(r.pnl<=-.08 for r in result.trades))


def accounts(db, specs, fresh):
    for w, years in PERIODS.items():
        a, z = db.span(*years)
        cases = ('std', 'strict', 'mature', 'cost', 'lag', 'hard') if w in MAIN else ('std', 'strict')
        for test in cases:
            execution = TESTS[test]
            books = {k:replay(db, s, (a, z), execution) for k, s in specs.items()}
            if w=='main' and test=='std':
                check_b(books['B'])
                for k, (n, cagr) in CHECKS[fresh].items():
                    obs = books[k].metrics()
                    emit('jReplica', mode=k, n=obs['n'], cagr=obs['cagr'], refN=n, refCagr=cagr,
                         match=int(obs['n']==n and abs(obs['cagr']-cagr)<.0001))
            for k, r in books.items():
                m = record(r)
                info = {p:m[p] for p in FIELDS}
                s = specs[k]
                end = z + 1 - execution.costs.lag - (19 if execution.mature else 0)
                info['signals'] = sum(bool(x) for x in s.orders[a:end])
                if w in MAIN and test in ('std','strict'):
                    audit = reconcile(db, r, execution)
                    info.update(auditGap=audit['gap'], maxHeld=audit['slots'])
                    if test == 'std':
                        ref = simulate(db, s.orders, years, unit=s.cap)
                        np.testing.assert_allclose(r.nav, ref.nav, rtol=0, atol=.0001)
                        assert [(u.ix,u.day,u.end,u.qty) for u in r.trades] == [
                            (u.ix,u.day,u.end,u.qty) for u in ref.trades]
                    if r.trades:
                        info.update(distribution(r))
                    if w!='late':
                        info['month'] = monthly(db, r)
                emit('jAccount', period=w, test=test, mode=k, **info)
            if w in MAIN and test in ('std','strict'):
                daylog = np.column_stack([np.log1p(r.series()) for r in books.values()])
                for block in (20,60,120):
                    for row in effects(daylog, books['B'].length, list(books), PAIRS, block):
                        emit('jDiff', period=w, test=test, block=block, **row)
    print('JOINT_ACCOUNTS_READY', flush=True)


def rolling(db, specs):
    keys = ['B', 'equalB', 'both8', 'joint', 'boost', 'trim']
    for months in (6, 12, 24):
        spans = windows(db.dates, months)
        for test in ('std', 'strict'):
            data = {k:window_rows(db, specs[k], spans, TESTS[test]) for k in keys}
            for period in ('main', 'full'):
                keep = np.array([db.year[a] >= MAIN[period][0] for a, b in spans])
                for k in keys:
                    controls = ['B', 'equalB', 'both8'] if k=='joint' else ['B']
                    for base in controls:
                        emit('jRoll', period=period, months=months, test=test, mode=k, control=base,
                             **stats(data[k][keep], data[base][keep]))
    print('JOINT_RESTARTS_READY', flush=True)
