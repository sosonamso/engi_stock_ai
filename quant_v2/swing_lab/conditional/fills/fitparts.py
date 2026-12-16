"""Re-estimate annual B after removing one feature group."""
from ...shortlist import prepare
from .learn_fits import learned
from .learn_compare import run


def study(db):
    top=prepare(db)
    run(db,learned(db,top))
