"""Report only aggregate statistics. Windows reset cash; continuous runs do not."""
from functools import lru_cache
import json
import sys
import traceback
import numpy as np

from .account import BASE, EXITS, STRESSES, matched, simulate, STANDARD

WINDOWS = dict(full=(2019, 2026), early=(2019, 2021), main=(2022, 2026),
               pre=(2022, 2025), late=(2024, 2026), **{str(i): (i, i) for i in range(2019, 2027)})


def encode(v):
    if isinstance(v, (float, int, np.number)):
        return round(float(v), 7) if np.isfinite(v) else None
    if isinstance(v, dict):
        return {k: encode(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [encode(x) for x in v]
    return v


def emit(kind, **payload):
    print('LABROW', kind, json.dumps(encode(payload), separators=(',', ':'), allow_nan=False), flush=True)


def neural_replication(mode, period, metrics, reference):
    """Track a numerical change separately from the exact B accounting checks.

    A different BLAS kernel can perturb fitted float32 weights even with a
    fixed seed. Check that the observed account is valid and report both
    results. Do not pick runs by agreement with the prior trading result.
    """
    observed = {k: metrics[k] for k in reference}
    assert metrics['n'] > 0 and 0 <= metrics['win'] <= 100
    assert all(np.isfinite(x) for x in observed.values())
    matches = all(np.isclose(observed[k], v, rtol=0., atol=.0001)
                  for k, v in reference.items())
    emit('replication', mode=mode, period=period, reference=reference,
         observed=observed, matched=int(matches))
    return matches


@lru_cache(maxsize=12)
def weights(n, block, reps=4000):
    # Resample disjoint trading-day blocks as units with replacement.
    k = (n+block-1)//block
    return np.random.default_rng(661234+n+block).multinomial(k, np.full(k, 1/k), reps).astype(float)


def aggregate(x, block):
    return np.add.reduceat(x, np.arange(0, len(x), block), axis=0)


def resample(x, block=20):
    return weights(len(x), block)@aggregate(x, block)


def interval(draw):
    finite = draw[np.isfinite(draw)]
    return np.percentile(finite, [2.5, 97.5]) if len(finite) else [np.nan, np.nan]


def uncertainty(results, baseline, block, family=None):
    """Paired annual log-return changes with within-grid simultaneous intervals.
    The bootstrap is descriptive. Rows from other research are not corrected here.
    """
    keys = list(results)
    diff = np.column_stack([np.log1p(r.series())-np.log1p(baseline.series())
                            for r in results.values()])*25200.
    raw = diff.mean(0)
    boot = resample(diff, block)/resample(np.ones((len(diff), 1)), block)
    sd = boot.std(0)
    use = (sd > 1e-10) & np.array([family is None or k in family for k in keys])
    margin = (np.percentile(np.max(np.abs((boot[:, use]-raw[use])/sd[use]), axis=1), 95)
              if use.any() else 0.)
    out = {}
    for j, k in enumerate(keys):
        r = results[k]
        sums = resample(r.block_stats(), block)
        n, wins, gp, gl = sums.T
        with np.errstate(divide='ignore', invalid='ignore'):
            ev = (gp-gl)*100/n
            wr = wins*100/n
            ratio = (gp/wins)/(gl/(n-wins))
        chunks = np.sort(aggregate(diff[:, j]/25200, block))
        out[k] = dict(delta=raw[j], ci=interval(boot[:, j]),
                      simultaneous=[raw[j]-sd[j]*margin, raw[j]+sd[j]*margin],
                      ev=interval(ev), win=interval(wr), ratio=interval(ratio),
                      minus2=100*np.expm1(chunks[:-2].sum()))
    return out


def compare(db, specs, windows=None, stresses=True, fixed=False, family=None):
    """specs: name -> (orders, rule, kwargs). The first account must be B."""
    assert next(iter(specs)) == 'B'
    for w, years in (windows or WINDOWS).items():
        variants = {'std': STANDARD}
        if (w in ['main', 'full'] or (w == 'late' and windows and 'main' not in windows)) and stresses:
            variants.update(STRESSES)
        for test, costs in variants.items():
            results = {k: simulate(db, orders, years, rule, costs, **kw)
                       for k, (orders, rule, kw) in specs.items()}
            ref = results['B']
            if w == 'main' and test == 'std':
                m = ref.metrics()
                np.testing.assert_allclose([m['total'], m['cagr'], m['dd'], m['n'], m['avg']],
                                           [152.11857, 20.56509, -19.15619, 552, 1.82268], atol=1.e-5)
            errors = {}
            if test == 'std' and not w.isnumeric():
                errors = {str(b): uncertainty(results, ref, b, family) for b in [20, 60]}
            for k, r in results.items():
                values = r.metrics()
                values.update({f'ci{b}': e[k] for b, e in errors.items()})
                if test == 'std' and w in ('full', 'main'):
                    times = db.dates[r.t0:r.last+1]
                    ends = [i+1 for i, d in enumerate(times) if i == len(times)-1 or d[:6] != times[i+1][:6]]
                    values['month'] = r.nav[ends]/r.nav[0]
                if test == 'std' and fixed and not w.isnumeric() and k in EXITS:
                    same = matched(db, ref, EXITS[k])
                    orig = np.array([u.pnl for u in ref.trades])
                    change = same-orig
                    values['matched'] = [len(orig), 100*same.mean(), 100*(same > 0).mean(),
                                         100*change.mean(), (change > 1e-9).sum(), (change < -1e-9).sum(),
                                         ((same <= 0) & (orig > 0)).sum(), ((same > 0) & (orig <= 0)).sum()]
                    if k == 'B':
                        np.testing.assert_allclose(same, orig)
                emit('account', period=w, mode=k, test=test, **values)


def validate_returns(db, orders):
    r = simulate(db, orders, WINDOWS['full'])
    checked = []
    for trade in r.trades:
        ix = trade.ix
        if db.t[ix] + 20 < db.days and np.isfinite(db.net[ix]):
            checked.append((trade.pnl, db.net[ix]))
    assert len(checked) > 800
    a, b = np.array(checked).T
    np.testing.assert_allclose(a, b, atol=1.e-10)
    emit('verification', checked=len(a), worst=abs(a-b).max(), known=len(r.trades))


def exits(db):
    db.train_b(variants=True)
    orders = db.top(db.base)
    validate_returns(db, orders)
    specs = {name: (orders, rule, {}) for name, rule in EXITS.items()}
    for name, scores in db.windows.items():
        if name != 'B':
            specs[name] = (db.top(scores), BASE, {})
    compare(db, specs, fixed=True)


def main(mode):
    from .data import Panel
    db = Panel()
    print('LAB_READY', mode, db.days, db.n, flush=True)
    from . import rebuild
    if rebuild.requested(mode):
        rebuild.run(db,mode)
    elif mode == 'exits':
        exits(db)
    elif mode in ('market_lstm', 'market_gru', 'market_cnn', 'market_mlp'):
        from .universe import universe
        universe(db,mode.split('_')[1])
    elif mode == 'hybrid':
        from .hybrid import hybrid
        hybrid(db)
    elif mode == 'gate':
        from .gate import gate
        gate(db)
    elif mode == 'control':
        from .matched_control import matched_control
        matched_control(db)
    elif mode == 'volatility':
        from .volatility import volatility
        volatility(db)
    elif mode == 'mechanism':
        from .mechanism import mechanism
        mechanism(db)
    elif mode == 'downside':
        from .downside import downside
        downside(db)
    elif mode == 'prospect':
        from .prospect import predict
        predict(db)
    elif mode in ('pairtime', 'retest'):
        from .head_to_head import head_to_head
        head_to_head(db,fresh=mode=='retest')
    elif mode == 'transfer':
        from .transfer import transfer
        transfer(db)
    elif mode == 'choice':
        from .choice import choice
        choice(db)
    elif mode == 'duel':
        from .duel import duel
        duel(db)
    elif mode == 'starts':
        from .exit_stability import starts
        starts(db)
    elif mode == 'stages':
        from .stages import stages
        stages(db)
    elif mode == 'paired':
        from .paired import paired
        paired(db)
    elif mode == 'episodes':
        from .episodes import episodes
        episodes(db)
    elif mode == 'overlap':
        from .overlap import overlap
        overlap(db)
    elif mode == 'capacity':
        from .capacity import capacity
        capacity(db)
    elif mode == 'calibration':
        from .calibration import calibration
        calibration(db)
    elif mode == 'screen':
        from .screen import screen
        screen(db)
    elif mode == 'timing':
        from .timing import timing
        timing(db)
    elif mode == 'blend':
        from .blend import blend
        blend(db)
    elif mode == 'vintage':
        from .vintage import vintage
        vintage(db)
    elif mode == 'relative':
        from .relative import relative
        db.train_b()
        validate_returns(db, db.top(db.base))
        relative(db)
    elif mode == 'stable':
        from .stability import DECAY, stability
        db.train_b(decay=DECAY)
        validate_returns(db, db.top(db.base))
        stability(db)
    elif mode in ('net', 'chart', 'check', 'flow', 'audit'):
        from .research import study
        study(db, mode)
    else:
        raise ValueError('unknown mode')
    print('LAB_COMPLETE', mode, flush=True)


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as exc:
        print('LAB_ERROR', type(exc).__name__, [t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
