"""Out-of-year score coverage and forecast calibration."""
from ...shortlist import prepare as shortlist
from .hold_points import dashboard
from .score_targets import make
from .score_model import prepare,evaluate
from .score_concentration import check


def study(db):
    mon=dashboard(db,shortlist(db))
    z=make(db,mon)
    w=prepare(z)
    check(z,w,mon)
    evaluate(z,w)
