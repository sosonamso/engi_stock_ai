"""Event-level measurement. Inference resamples whole blocks of market days."""
import numpy as np

from ..rebuild.validation import circular_sum
from .outcomes import TIME, BROKEN, STOP


def auc(y, p):
    y = y.astype(bool)
    if y.sum() == 0 or y.all():
        return np.nan
    rank, count = np.unique(p, return_inverse=True, return_counts=True)[1:]
    mid = (np.cumsum(count)-.5*count+.5)[rank]
    return (mid[y].mean()-(y.sum()+1)*.5)/(~y).sum()


def describe(out, group):
    ii = group & out.fill
    n = ii.sum()
    r = out.net[ii]*100
    base = dict(signals=group.sum(), completed=(group & out.mature).sum(), n=n)
    if not n:
        return base
    win = r > 0
    g, l = r[win], -r[~win]
    return dict(**base, success=out.hit[ii].sum(), hit=100*out.hit[ii].mean(),
                bad=100*out.loss[ii].mean(), stop=(out.reason[ii] == STOP).sum(),
                timeout=(out.reason[ii] == TIME).sum(), broken=(out.reason[ii] == BROKEN).sum(),
                gap=out.gap[ii].sum(), tie=out.tie[ii].sum(), lock=out.lock[ii].sum(),
                win=100*win.mean(), ev=r.mean(), winamt=g.mean() if len(g) else None,
                lossamt=l.mean() if len(l) else None, pf=g.sum()/l.sum() if l.sum() else None,
                worst=r.min(), tail=np.sort(r)[:int(np.ceil(.05*n))].mean(),
                deep=(r <= -6).sum(), days=out.days[ii].mean(), target=100*(out.target[ii].mean()-1))


def blocks(e, out, group, span, block, reps=4000):
    start, end = span
    ii = group & out.fill
    if ii.sum() < 5:
        return {}
    z = np.zeros((end+1-start, 4))
    np.add.at(z, e.t[ii]-start, np.column_stack([np.ones(ii.sum()), out.hit[ii], out.net[ii],
                                                out.net[ii] > 0]))
    total = circular_sum(z, block, reps, 72240+start+block)
    nonempty = total[total[:, 0] > 0]
    if len(nonempty) < .8*reps:
        return {}
    values = nonempty[:, 1:]/nonempty[:, :1]*100
    lo, hi = np.percentile(values, [2.5,97.5], axis=0)
    return dict(hitCI=[lo[0], hi[0]], evCI=[lo[1], hi[1]], winCI=[lo[2], hi[2]],
                active=(z[:,0] > 0).sum())
