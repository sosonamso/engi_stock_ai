"""Secondary robustness checks after the date effect. No change to the live model."""
import numpy as np

from .account import BASE, simulate, Costs
from .diagnostics import summarize
from .evaluate import emit, compare, validate_returns, aggregate
from .research import fit_years, context
from .vintage import COMPARE
from .confirm import rolling


def sleeve(db, specs):
    """Allocate 100M KRW into independent whole-share subaccounts once.
    Report only portfolio metrics. Do not double count overlapping names as new wins.
    """
    for w in ['long', 'prior', 'early', 'pre', 'main', 'full', 'late', '2026']:
        for variant, cost in [('std', Costs()), ('stress', Costs(slip=.002, through=.002, cut=1., lag=2))]:
            def part(mode, pct):
                return simulate(db, specs[mode][0], COMPARE[w], costs=cost, capital=1e8*pct)
            base = part('B', 1.)
            for fraction in [.7, .5]:
                main = part('B', fraction)
                for mode in ['cash', 'dayATR', 'sampleMean', 'atr8', 'weakMid']:
                    if mode == 'cash':
                        nav = main.nav+1e8*(1-fraction)
                        active = main.nav[:-1]*main.exposure
                    else:
                        alt = part(mode, 1.-fraction)
                        nav = main.nav+alt.nav
                        active = main.nav[:-1]*main.exposure+alt.nav[:-1]*alt.exposure
                    assert abs(nav[0]-1e8) < .001
                    daily = nav[1:]/nav[:-1]-1.
                    delta = 25200*(np.log1p(daily)-np.log1p(base.series()))
                    emit('sleeve', mode=mode, period=w, test=variant, B=fraction,
                         total=100*(nav[-1]/nav[0]-1),
                         cagr=100*((nav[-1]/nav[0])**(1/main.length)-1),
                         dd=100*(nav/np.maximum.accumulate(nav)-1).min(),
                         sharpe=np.sqrt(252)*daily.mean()/daily.std(),
                         exposed=100*(active/nav[:-1]).mean(), delta=summarize(delta))


def screen(db):
    db.train_b(first=2016)
    rows = db.top(db.base)
    validate_returns(db, rows)
    def gate(cohort, flag):
        return [row if allowed else [] for row, allowed in zip(cohort, flag)]
    def remove(n):
        shortlist = []
        for row in rows:
            keep = set(sorted(row, key=lambda k: db.x[k, 32])[:n])
            shortlist.append([k for k in row if k in keep])
        return shortlist
    safe = remove(8)
    signals = []
    for shift in (0, 1001, 2002):
        pred, _, _ = fit_years(db, [(f'ctx{shift}', context, (64, 32, 16), 3, False)],
                               first=2016, shift=shift)
        signals.append(pred[f'ctx{shift}'][:, 0].copy())
    def high(p):
        return np.array([p[r].max() if r else -1 for r in rows])
    a, b, c = map(high, signals)
    mean = high(sum(signals)/len(signals))
    br20, br60 = db.breadth.T
    specs = {'B': (rows, BASE, {}), 'atr8': (safe, BASE, {})}
    def add(key, source, allowed):
        specs[key] = (gate(source, allowed), BASE, {})
    add('dayATR', safe, a >= .60)
    add('second', safe, b >= .60)
    add('third', safe, c >= .60)
    add('sampleMean', safe, mean >= .60)
    add('majority', safe, np.median([a,b,c], axis=0) >= .60)
    add('allThree', safe, np.minimum.reduce([a,b,c]) >= .60)
    for n in (7, 9, 10):
        add(f'dayATR{n}', remove(n), a >= .60)
    for cut in [.55, .575, .625, .65]:
        add(f'dayATRp{cut}', safe, a >= cut)
    # A simple chart-free control uses the fractions of names above their averages.
    add('weakMid', safe, br60 < .65)
    add('mid', safe, (br60 > .35) & (br60 < .65))
    add('weak', safe, br60 <= .35)
    add('breadth15', safe, br20-br60 >= .15)
    add('breadth20', safe, br20-br60 >= .20)
    for cut in [.55, .60, .65, .70, .75]:
        add(f'cool{cut}', rows, br60 < cut)
    m = simulate(db, specs['dayATR'][0], COMPARE['long']).metrics()
    # Do not discard a different result if floating-point dispatch changes a gate.
    # Still require exact B reproduction in compare and trade-level validation.
    emit('recheck', mode='dayATR', period='long', n=m['n'], win=m['win'],
         referenceN=274, referenceWin=64.2335766, total=m['total'])
    assert m['n'] > 0 and np.isfinite(m['avg'])
    compare(db, specs, windows=COMPARE)
    keep = {k: specs[k] for k in ['B', 'dayATR', 'second', 'third', 'sampleMean', 'atr8',
                                 'weakMid', 'breadth15', 'breadth20', 'cool0.65']}
    rolling(db, keep, first=2016, sessions=504)
    for w in ['prior', 'early', 'pre', 'main', 'full', 'long', '2026']:
        lo, hi = db.span(*COMPARE[w])
        for name, (order, rule, kw) in keep.items():
            use = np.array([bool(x) for x in order])[lo:hi+1]
            ref = a[lo:hi+1] >= .6
            r = simulate(db, order, COMPARE[w])
            days = r.block_stats()[:, 0]
            block = aggregate(np.log1p(r.series()), 20)
            groups = aggregate(days, 20)
            trades = r.trades
            emit('screen', mode=name, period=w, count=use.sum(), same=(use & ref).sum(),
                 union=(use | ref).sum(), entry=(days > 0).sum(), blocks=(groups > 0).sum(),
                 minus2=100*np.expm1(np.sort(block)[:-2].sum()),
                 wins=sum(t.pnl > 0 for t in trades), n=len(trades),
                 starts=(use & np.r_[True, ~use[:-1]]).sum(),
                 above20=100*br20[lo:hi+1][use].mean() if use.any() else None,
                 above60=100*br60[lo:hi+1][use].mean() if use.any() else None)
    sleeve(db, specs)
