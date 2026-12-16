"""Next-open trade prediction after an observed daily close above the high."""
from .cupvalue import run


def study(db):
    run(db,True)
