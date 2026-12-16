"""Anonymous score replay with timing and matched-placebo controls."""
from ...shortlist import prepare
from ...evaluate import emit
from .hold_points import dashboard
from .score_tape import inspect,events,replay
from .score_path import describe,matching,pairs


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    inspect(db,mon)
    a=events(db,mon)
    replay(a)
    describe(a)
    m=matching(a)
    emit('rsPointCoverage',events=len(a.t),pairs=len(m.i),missing=m.skipped,
       current=a.sets['high'].sum(),prior=a.sets['after'].sum())
    for tag in ('start','breakout'):pairs(a,m,tag)
