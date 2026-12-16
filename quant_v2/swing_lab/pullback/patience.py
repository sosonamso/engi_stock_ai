"""Re-evaluate one new decision when a base forms. No backdated orders."""
import numpy as np
from ..data import SEG,O,C,H,L,VOL
from ..evaluate import emit
from .events import Events,find,features
from .walk import labels,annual,PRIMARY
from .metrics import describe,blocks
from .report import masks,report,STRESS
from .outcomes import play


def wait(db,e,kind):
    """First qualifying bar in sessions 2–8 after the original dip.
    A closing breakout or a drawdown below 88% cancels the initial setup.
    """
    if kind not in ('higher','dry','pause'):
        raise ValueError('pattern')
    active = np.ones(len(e),bool)
    vpeak = db.tape[db.lut[e.day[:,None]+np.arange(-4,1),e.sid[:,None]],VOL].mean(1)
    selections = []
    for lag in range(1,9):
        ii = np.flatnonzero(active & (e.t+lag<db.days))
        s,k = e.t[ii]+lag,e.sid[ii]
        bars = db.tape[db.lut[s[:,None]+np.arange(-2,1),k[:,None]]]
        op,cl,hi,lo,vol = bars[:,:,[O,C,H,L,VOL]].transpose(2,0,1)
        keep = ((cl[:,-1] >= e.peak[ii]*.88) & (cl[:,-1] < e.peak[ii]) &
                (bars[:,-1,SEG] > 0) & (bars[:,-1,SEG] == bars[:,-2,SEG]))
        active[ii] &= keep
        if lag < 2:
            continue
        if kind=='higher':
            trigger = ((lo[:,-2] <= lo[:,-3]) & (lo[:,-1] > lo[:,-2]) &
                       (cl[:,-1] > cl[:,-2]) & (cl[:,-1] > op[:,-1]))
        elif kind=='dry':
            trigger = ((vol.mean(1) <= .60*vpeak[ii]) &
                       (hi.max(1)-lo.min(1) <= 1.8*db.x[e.ix[ii],32]*cl[:,-1]))
        else:
            trigger = np.full(len(ii),lag==3)
        fired = trigger & keep
        active[ii[fired]] = False
        for j,d,name in zip(ii[fired],s[fired],k[fired]):
            hit = np.flatnonzero(db.sid[db.sl(d)]==name)
            if len(hit):
                selections.append((db.ptr[d]+hit[0],j))
    pairs = np.asarray(sorted(selections),int).reshape(-1,2)
    ix,source = pairs.T
    return Events(ix,db.t[ix],db.sid[ix],e.peak[source],e.day[source],e.base[source],e.t[source])


def delayed(db,e):
    x,seq = features(db,e)
    since = e.t-e.origin
    # Explicitly distinguish the first dip and the new decision.
    original = db.tape[db.lut[e.origin,e.sid]]
    here = db.tape[db.lut[e.t,e.sid]]
    extra = np.column_stack([since,here[:,C]/original[:,C]-1,
                             (here[:,L]-original[:,L])/original[:,C],
                             np.log(here[:,VOL]/original[:,VOL])])
    return np.column_stack([x,extra]).astype('f4'),seq


def study(db):
    raw = find(db)
    for kind in ('pause','higher','dry'):
        e = wait(db,raw,kind)
        out,y = labels(db,e)
        fit = annual(db,e,*delayed(db,e),y,out,PRIMARY,tag=kind)
        report(db,fit,kind,short=True)
        for label,year,last in [('dev',2019,2023),('test',2024,2026)]:
            span = db.span(year,last)
            baseline = (e.t>=span[0])&(e.t<=span[1])
            original = (raw.t>=span[0])&(raw.t<=span[1])
            emit('pbPatient',group=kind,period=label,first=original.sum(),new=baseline.sum(),
                 delay=(e.t-e.origin)[baseline].mean(),**describe(out,baseline))
            pick = masks(db,fit)['q90'] & baseline
            for case in ('stop3','stop5','close','hard'):
                v = play(db,e,STRESS[case])
                emit('pbWaitStop',group=kind,period=label,mode=case,**describe(v,pick),
                     **blocks(e,v,pick,span,20))
