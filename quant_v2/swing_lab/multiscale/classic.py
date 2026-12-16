"""Sensitivity to documented handle/rally retracements and a volume confirmation."""
from dataclasses import replace
import numpy as np
from .cup import scan,take
from .cuptrades import trigger
from .bars import calendar
from .formation import PERIODS
from .measure import stats
from .walk import FIXED
from .slowpivot import FAST,SLOW,HARD
from ..lead.tickets import paths
from ..lead.signals import leadership
from ..lead.explain import costlier
from ..pullback.outcomes import play
from ..evaluate import emit


def filters(tr,c):
    g=c.geometry
    m=c.mask
    # Values are dimensionless. The depth ratio uses left high minus
    # previous 60-close low. The handle ratio uses right high minus trough.
    prior=1.-1./np.maximum(1.e-6,1.+g['prior'])
    recovery=np.maximum(1.e-6,1.-g['bottom']/g['rim'])
    price=g['handle']<=recovery/3.+1.e-8
    standard=m['strict']&price&(g['right']<=20)
    depth=g['depth']
    tt=tr.trend[c.e.ix]
    return dict(strict=m['strict'],small=m['strict']&price,standard=standard,
                half=standard&(depth<=.50*prior),third=standard&(depth<=prior/3.),
                trendOnly=m['strict']&tt,dry=standard&m['dry'],strong=standard&tt,
                allSignals=standard&tt&m['dry'],volume=m['strict']&m['burst'],
                classicBurst=standard&m['burst'],complete=standard&m['burst']&m['dry']&tt)


def explore(db,tr,c,confirm,sample):
    rules=filters(tr,c)
    e=c.e
    if not confirm:
        li=trigger(db,c)
        outs={k:(paths(db,e,li,r,rules['strict'])[0],r.maturity) for k,r in
              [('fast',FAST),('slow',SLOW),('hard',HARD)]}
    else:
        long=replace(FIXED,gain=.15,stop=.07,days=20)
        outs={k:(play(db,e,r),r.maturity) for k,r in
              [('fast',FIXED),('slow',long),('hard',costlier(long))]}
    group='confirmed' if confirm else 'pending'
    for tag,sel in rules.items():
        if sample!='broad' and tag!=sample:continue
        if not confirm and tag in ('volume','classicBurst','complete'):continue
        for p,yr in PERIODS.items():
            for case,(v,h) in outs.items():
                if sample!='broad' and case!='slow':continue
                emit('mxClassic',period=p,group=group,sample=sample,mode=tag,rule=case,
                     **stats(e,v,sel,db.span(*yr),h,ci=case=='slow' and tag in
                              ('strict','standard','half','classicBurst')))


def study(db):
    tr=leadership(db)
    cal=calendar(db.dates)
    for confirm in (False,True):
        raw=scan(db,tr.valid,cal,confirm=confirm)
        explore(db,tr,take(raw),confirm,'broad')
        for k,m in filters(tr,raw).items():
            if k in ('standard','half','strict','allSignals','classicBurst') and m.any():
                explore(db,tr,take(raw,m),confirm,k)
