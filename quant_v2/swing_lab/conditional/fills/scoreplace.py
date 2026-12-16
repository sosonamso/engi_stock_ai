"""Placebo accounts on the same dates plus independent month restarts."""
from ...shortlist import prepare
from ..features import features
from .execution import plan
from .hold_points import dashboard
from .liquid_scores import flagset
from .liquid_placebo import prepare as reference,compare,restarts


def study(db):
    top=prepare(db)
    z=flagset(db,dashboard(db,top),features(db))
    b=plan(db,top,'regular').opening
    for name in ('main','before','middle','2026'):
        c=reference(z,b,z.spans[name])
        setups=compare(c,name)
        if name=='main':restarts(c,setups)
        del c,setups
