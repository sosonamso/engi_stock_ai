"""Diagnostics only. Preserve the timing of nominations or their counts by year."""
import numpy as np

from ..evaluate import emit
from ..rebuild.book import Strategy, TESTS, replay
from .accounts import MAIN

FIELDS = ('cagr','dd','n','win','avg','exposure')


def random_rows(days, sid, generator, sticky=False):
    """8-name pool, original nomination count. Second control preserves repeated names."""
    orders = [[] for _ in days]
    scores = {}
    for t, d in enumerate(days):
        if d is not None and d.m and d.l:
            if sticky:
                keys = [(t//20, int(sid[j])) for j in d.low]
                for k in keys:
                    if k not in scores:
                        scores[k] = generator.random()
                noise = [scores[k] for k in keys]
            else:
                noise = generator.random(len(d.low))
            orders[t] = [d.low[i] for i in np.argsort(noise)[:len(d.mix)]]
    return orders


def shifted_rows(days, year, rng):
    """Move a whole joint mask in eligible-day time. No access to future returns."""
    out = [[] for _ in days]
    candidates = [t for t,d in enumerate(days[:-1]) if d is not None]
    x = np.array(candidates,int)
    for y in np.unique(year[x]):
        t = x[year[x]==y]
        mask = [days[j].state=='both' for j in t]
        alt = np.roll(mask, rng.integers(len(t)))
        assert alt.sum()==sum(mask)
        for j in t[alt]:
            out[j] = days[j].mix
    return out


def controls(db, days, specs, reps=500):
    rng = np.random.default_rng(1525701)
    def vector(spec, period, test):
        a = replay(db, spec, db.span(*MAIN[period]), TESTS[test]).metrics()
        return [a[k] for k in FIELDS]
    for test in ('std','strict'):
        for mode in ('names','persistent','dates'):
            results = {'main':[], 'full':[]}
            for _ in range(reps):
                rows = (shifted_rows(days,db.year,rng) if mode=='dates'
                        else random_rows(days,db.sid,rng,mode=='persistent'))
                for period, group in results.items():
                    group.append(vector(Strategy(rows),period,test))
            for period, trial in results.items():
                values = np.array(trial)
                obs = np.array(vector(specs['joint'],period,test))
                assert np.isfinite(values).all() and np.isfinite(obs).all()
                emit('jPlacebo',period=period,test=test,mode=mode,n=len(trial),fields=FIELDS,
                     actual=obs, dist=np.percentile(values, [2.5,50,97.5],axis=0),
                     above=(values>=obs).sum(0))
    print('JOINT_CONTROLS_READY', flush=True)
