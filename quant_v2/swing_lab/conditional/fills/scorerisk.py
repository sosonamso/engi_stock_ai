"""Incremental sizing tests with the adverse early-market result included."""
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..features import features
from .hold_points import dashboard,historical
from .scorevintage import version,INTERVALS
from .execution import plan
from .liquid_scores import flagset,offer
from .contest import bands
from .liquid_budget import prepare_book,run,verify,MENU,BRIEF,REFERENCE

REPS=4000
MAIN=('all','early','prior','main','2020','2026','recent')


def compare(z,b,q,floor,p,calibration,tag):
    span=z.db.span(*INTERVALS[p])
    s=prepare_book(z,b,q,span)
    info=dict(period=p,origin=calibration,group=tag,floor=floor)
    full=calibration=='replica' and tag=='regular' and p in MAIN
    cases=list(MENU) if full else list(BRIEF)
    values={}
    for key in cases:
        r=run(s,MENU[key])
        if key in REFERENCE and p in MAIN:
            emit('rsSizeMatch',mode=key,**info,error=verify(s,r,tag,key,floor))
        emit('rsSizeBook',mode=key,**info,**r.stats)
        values[key]=r
    if (not full or p not in ('all','main','early') or floor!='liquid'):return
    pairs=[(k,'base') for k in cases if k!='base']+[(k,'full') for k in cases if k not in ('base','full')]
    x=np.column_stack([np.diff(np.log(v.nav)) for v in values.values()])
    for metric,row in bands(x,cases,pairs,s.duration,60,REPS):
        emit('rsSizeCompare',metric=metric,**info,**row)


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    f=features(db)
    history=[(db.dates[t],db.dates[t+20],int(mon.regime[t]),db.base[db.sl(t)],historical(db,t))
          for t in range(db.days-20) if db.year[t]>=2016]
    for cal in ('replica','grow'):
        z=flagset(db,mon,f,first=2019,points=version(db,mon,history,cal))
        for tag in ('regular','hard'):
            b=plan(db,top,tag).opening
            for floor in ('liquid','tenBn'):
                if cal!='replica' and floor!='liquid':continue
                q=offer(z,floor,tag)
                for p in INTERVALS:
                    if p not in MAIN and (cal!='replica' or tag!='regular' or floor!='liquid'):continue
                    compare(z,b,q,floor,p,cal,tag)
