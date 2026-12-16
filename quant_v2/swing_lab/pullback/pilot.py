"""Development checks. No holdout outcomes in this report."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from .events import find, confirm, shape
from .outcomes import play, PRIMARY
from .metrics import describe


def study(db):
    raw = find(db)
    end = db.span(2011, 2023)[1]
    raw = raw.subset(raw.t+20 <= end)
    for kind, e in [('dip', raw), ('confirm', confirm(db, raw))]:
        out = play(db, e)
        assert (e.t+10 <= end).all()
        for yr in range(2011, 2024):
            emit('pbPilot', group=kind, year=yr, **describe(out, db.year[e.t] == yr))
        g = np.vstack([shape(db, e.subset(slice(i, i+2048))) for i in range(0,len(e),2048)])
        use = db.year[e.t] >= 2016
        masks = {'all': use, 'rising': db.allowed[e.t], 'weak': ~db.allowed[e.t],
                 'dry': g[:,6] < np.log(.6), 'highVol': g[:,6] >= 0, 'tight': db.x[e.ix,32] < .035,
                 'strong': (g[:,6]<np.log(.6)) & (g[:,3]>.6) & db.allowed[e.t],
                 'wick': g[:,17] >= .45, 'shallow': g[:,2] > -.06, 'deep': g[:,2] <= -.08}
        for label, mask in masks.items():
            emit('pbPilotGroup', group=kind, mode=label, **describe(out, use & mask))
        for s in (.03, .04, .05, .06):
            for g0 in (.06, .08, .10):
                other = play(db, e, replace(PRIMARY, stop=s, gain=g0))
                emit('pbPilotRules', group=kind, stopLine=s, goal=g0, **describe(other, use))
