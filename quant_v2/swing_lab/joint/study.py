"""Owner-dispatched comparative research with no writes to the pre-open journal."""
from .fit import fit
from .accounts import accounts, rolling
from .candidates import compare
from .placebo import controls


def study(db, fresh=False):
    assert db.dates[0]=='20100104' and db.dates[-1]=='20261214'
    assert db.days==4172 and db.n==2212879
    days,specs = fit(db, fresh)
    compare(db,days)
    accounts(db,specs,fresh)
    rolling(db,specs)
    controls(db,days,specs)
    print('JOINT_FINISHED', 'fresh' if fresh else 'reference', flush=True)
