"""Exit-only comparison and shared account summaries for frozen swing studies."""
from __future__ import annotations
import numpy as np
from .account import Costs, Rule, BASE, simulate, matched
from .data import HOLD
from .evaluate import emit, validate_returns, resample, interval
from .research import context, fit_years
from .vintage import COMPARE, DECAY

STAGES = {f'{kind}{n}': Rule(((1+n/100, 1.),) if kind == 'all'
                             else ((1+n/100, .5), (1.30, 1.)))
          for kind in ('all', 'half') for n in (15, 13, 10)}
COSTS = {'std': Costs(), 'late': Costs(lag=2), 'cost': Costs(slip=.002, through=.002),
         'hard': Costs(lag=2, slip=.002, through=.002, cut=1.), 'mature': Costs()}


def low_atr(db, rows, n=8):
    def cut(row):
        keep = set(sorted(row, key=lambda j: db.x[j, 32])[:n])
        return [j for j in row if j in keep]
    return [cut(row) for row in rows]


def gated(orders, flags):
    assert len(orders) == len(flags)
    return [row if ok else [] for row, ok in zip(orders, flags)]


def execute(db, orders, period, scenario='std', rule=BASE, slots=10, unit=None):
    years = COMPARE[period]
    if scenario == 'mature':
        # Same quote history for exits, no new signals with truncated outcomes.
        _, end = db.span(*years)
        orders = orders[:end-HOLD+1]+[[] for _ in range(HOLD)]
    r = simulate(db, orders, years, rule=rule, costs=COSTS[scenario], slots=slots, unit=unit)
    if scenario == 'mature':
        assert not any(tr.reason == 'end' for tr in r.trades)
    return r


def check_b(r):
    m = r.metrics()
    np.testing.assert_allclose([m['n'],m['total'],m['dd'],m['avg']],
                               [552,152.11857,-19.15619,1.82268], rtol=0, atol=1.e-5)


def describe(db, r, detailed=False, rule=BASE):
    """One buy counts once, even when more than one fill closes it."""
    a = r.metrics()
    by_day = r.block_stats()
    a['entryDays'] = (by_day[:,0] > 0).sum()
    a['firstHit'] = sum(tr.peak >= rule.levels[0][0]-1.e-10 and
                        tr.qty*rule.levels[0][1] >= 1 for tr in r.trades)
    if detailed:
        dates = db.dates[r.t0:r.last+1]
        ends = [i+1 for i, d in enumerate(dates)
                if i == len(dates)-1 or dates[i+1][:6] != d[:6]]
        a['month'] = r.nav[ends]/r.nav[0]
        for block in (20,60):
            n,w,profit,loss = resample(by_day, block).T
            with np.errstate(invalid='ignore', divide='ignore'):
                a['wr'+str(block)] = interval(100*w/n)
                a['ev'+str(block)] = interval(100*(profit-loss)/n)
    return a


def fixed_result(ref, new):
    orig = np.array([x.pnl for x in ref.trades])
    assert len(new) == len(orig)
    if not len(orig):
        return dict(n=0)
    return dict(n=len(orig),win=100*(new>0).mean(),avg=100*new.mean(),
                delta=100*(new-orig).mean(),better=(new>orig+1.e-9).sum(),
                worse=(new<orig-1.e-9).sum(),saved=((new>0)&(orig<=0)).sum(),
                lost=((new<=0)&(orig>0)).sum())


def stages(db):
    db.train_b(first=2016, decay=DECAY)
    top = db.top(db.base)
    safe = low_atr(db, top)
    validate_returns(db, top)
    check_b(execute(db, top, 'main'))
    spread = db.breadth[:,0]-db.breadth[:,1] >= .20
    pred,_,_ = fit_years(db,[('ctx',context,(64,32,16),3,False)],first=2016)
    p = pred['ctx'][:,0]
    high = np.array([bool(row) and p[row].max()>=.60 for row in top])
    smooth = sum(db.windows[k] for k in DECAY)/len(DECAY)
    choices = {'B':(top,10), 'safe':(safe,10), 'timing':(gated(safe,high),10),
               'breadth':(gated(safe,spread),10), 'both':(gated(safe,high&spread),10),
               'recent5':(db.top(db.windows['H2.5'],n=5),5),
               'recent6':(db.top(smooth,n=6),6)}
    for name,(orders,slots) in choices.items():
        for w in COMPARE:
            core = w in ('long','main','full','pre')
            for case in (COSTS if w in ('long','main') else ['std']):
                ref = execute(db, orders, w, case, slots=slots)
                for mode,rule in STAGES.items():
                    r = ref if mode=='all15' else execute(db,orders,w,case,rule,slots)
                    data = describe(db,r,core and case=='std',rule)
                    if case=='std' and core:
                        new = matched(db,ref,rule)
                        data['fixed'] = fixed_result(ref,new)
                        if mode=='all15':
                            np.testing.assert_allclose([t.pnl for t in ref.trades],new,atol=1.e-10)
                    if name=='B' and w=='main' and case=='std' and mode=='all10':
                        assert data['n']==615 and abs(data['cagr']-16.56) < .01
                    emit('exitStudy',group=name,mode=mode,period=w,test=case,**data)
