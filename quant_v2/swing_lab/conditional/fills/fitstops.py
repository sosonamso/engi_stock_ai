"""Trade a closing-time alert only at a later valid open, with unchanged B ranks."""
from dataclasses import replace
import numpy as np

from ...shortlist import prepare
from ...evaluate import emit
from ..ledger import simulate
from ..statistics import period
from .learn_compare import BASES,STAT,ERAS,RANGES
from .execution import plan,recovery_arms
from .hold_trials import tables
from .deployment import capacity
from .contest import bands
from .stop_touch import MODES,PAIRS,Replay,templates,attribution,split,summaries

REPS=4000


def execute(db,entry,orig,group,addon,spans):
    rules=templates(orig,entry)
    replay=Replay(db,rules)
    for p,span in spans.items():
        for case in BASES:
            if (group=='hard')!=(case=='adverse'):continue
            use=case in ('normal','limited')or p in ('all','main','recent')
            cap=capacity(5 if case=='limited'else 0)
            other=[addon]if case=='withR'else []
            base=simulate(db,[orig]+other,span,participation=cap)
            meta=dict(period=p,entry=entry,case=case)
            books={}
            for name in MODES:
                r=simulate(db,[rules[name]]+other,span,participation=cap)
                if name=='atrClose':
                    np.testing.assert_allclose(r.nav,base.nav,rtol=0,atol=1.e-5)
                    assert r.offered==base.offered and len(r.trades)==len(base.trades)
                assert not r.checks['unresolved'] and r.checks['minCash']>-.01
                books[name]=r
                m=r.metrics()
                fields=STAT+['target','stop','days','tail']
                emit('rsExitCash',**meta,mode=name,r2=sum(not db.allowed[db.t[v.ix]] for v in r.trades),
                     **{k:m[k]for k in fields})
            if not use:continue
            z=np.column_stack([v.series()[1:] for v in books.values()])
            assert len(z)==span[1]-span[0] and all(v.nav[0]==v.nav[1]for v in books.values())
            for metric,ci in bands(np.log1p(z),list(MODES),PAIRS,base.length,60,REPS):
                emit('rsExitCI',metric=metric,**meta,block=60,**ci)
            for close,low in (('atrClose','atrLow'),('fixedClose','fixedLow')):
                a,b=[attribution(replay,books[k],close,low,k)for k in (close,low)]
                r=split(a,b,base.nav[0])
                assert abs((books[low].nav[-1]-books[close].nav[-1])/1.e6-r['diff'])<1.e-6
                emit('rsExitJoin',**meta,mode=low,control=close,**r)
                for v in summaries(a['hits'],span,REPS):
                    emit('rsExitHit',**meta,mode=low,control=close,**v)


def study(db):
    top=prepare(db)
    addon=replace(recovery_arms(db)['regular'],daily=2)
    spans={p:period(db,ERAS[p])for p in RANGES}
    for g in ('regular','hard'):
        for e,src in tables(plan(db,top,g)).items():
            execute(db,e,src,g,addon,spans)
