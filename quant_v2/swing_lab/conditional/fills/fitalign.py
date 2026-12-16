"""Test labels aligned with fees, stops and unfilled orders."""
from ...shortlist import prepare
from .learn_outcomes import archive
from .learn_fits import learned
from .learn_compare import run


def study(db):
    top=prepare(db)
    box=archive(db,top)
    run(db,learned(db,top,box),box)
