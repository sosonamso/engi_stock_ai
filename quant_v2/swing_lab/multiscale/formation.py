"""A shape test separated from network training and economic prediction."""
from dataclasses import replace
import numpy as np
from .bars import calendar
from .cup import scan,take,annotate,sector_up
from .walk import FIXED,TIME,LONG,HARD
from .measure import stats
from ..evaluate import emit
from ..lead.signals import leadership
from ..lead.statistics import observed
from ..rebuild.validation import circular_sum
from ..pullback.outcomes import play

PERIODS=dict(test=(2024,2026),prior=(2020,2023),since=(2020,2026),
             vintage=(2012,2019),whole=(2012,2026))


def matched(db,cups,out,case,control,tr,period,span,**meta):
    """Each pattern receives one vote, with unfilled orders contributing 0."""
    e=cups.e
    u,s=observed(e,out,span)
    ok=u&s.mature
    names=cups.mask[case]&ok
    alternatives=cups.mask[control]&~cups.mask[case]&ok
    a,b=span
    if names.sum()<10:return
    x=np.column_stack([db.z[e.ix][:,[2,3,32,44]],tr.score[e.ix],tr.trend[e.ix]*.5])
    values=100*np.column_stack([np.nan_to_num(s.net),s.hit,s.fill])
    days=np.zeros((b+1-a,7))
    for t in np.unique(e.t[names]):
        j=np.arange(*np.searchsorted(e.t,[t,t+1]))
        group=j[alternatives[j]]
        if len(group)<3:continue
        for i in j[names[j]]:
            near=group[np.argsort(np.square(x[group]-x[i]).sum(1),kind='stable')[:3]]
            days[t-a]+=np.r_[1.,values[i],values[near].mean(0)]
    if days[:,0].sum()<10:return
    def mean(q):
        return q[...,1:4]/q[...,0,None],q[...,4:]/q[...,0,None]
    left,right=mean(days.sum(0))
    rec=dict(ours=left,other=right,diff=left-right,offered=names.sum(),
             paired=days[:,0].sum(),dates=(days[:,0]>0).sum())
    for d in (20,60):
        samples=circular_sum(days,d,4000,a+1031+d)
        keep=samples[samples[:,0]>0]
        if len(keep)>3600:
            p,q=mean(keep)
            rec['ci'+str(d)]=np.percentile(p-q,[2.5,97.5],axis=0)
    emit('mxMatchedCup',mode=case,control=control,period=period,**meta,**rec)


def explore(db,tr,cal,up,weekly,confirm):
    raw=annotate(scan(db,tr.valid,cal,weekly,confirm),tr,up,db)
    name=('week' if weekly else 'day')+('Break' if confirm else 'Ready')
    frame=take(raw)
    e=frame.e
    m=frame.mask
    emit('mxUniverse',group=name,count=len(raw.e),distinct=len(e),
         days=len(np.unique(e.t)),symbols=len(np.unique(e.sid)),
         filters={k:int(v.sum()) for k,v in raw.mask.items()})
    cases=['all','feasible','base','loose','round','strict','noCup','quiet','loud',
           'pointed','noRise','offcenter','ready','trend','strong','elite','peer','quietPeer',
           'anyQuietLeader','active','paused']
    if confirm:cases+=['burst','launch','quietLaunch','complete']
    fixed=play(db,e,FIXED)
    outs={'fixed':(fixed,10),'time':(play(db,e,TIME),10),'long':(play(db,e,LONG),20),
          'hard':(play(db,e,HARD),10),'late':(play(db,e,replace(FIXED,lag=2)),11)}
    for pr,years in PERIODS.items():
        span=db.span(*years)
        for k in cases:
            r=stats(e,fixed,m[k],span,ci=k in ('all','strict','quiet','launch','round','peer'))
            emit('mxCup',group=name,period=pr,mode=k,rule='fixed',**r)
            if k not in ('all','feasible','strict','quiet','peer','strong','launch','complete','quietPeer'):continue
            for tag,(out,lag) in outs.items():
                if tag=='fixed':continue
                emit('mxCup',group=name,period=pr,mode=k,rule=tag,**stats(e,out,m[k],span,lag,ci=False))
        for v,control in [('strict','feasible'),('quiet','feasible'),('strict','all'),
                          ('round','loose'),('peer','leaders')]:
            if not confirm and control=='all':continue
            matched(db,frame,fixed,v,control,tr,pr,span,group=name)
    # A broader baseline cooldown might hide some later valid shapes. Separately
    # record the first date selected by each rule on its own raw candidates.
    for k in ['strict','quiet','peer']+(['launch','complete'] if confirm else []):
        if not raw.mask[k].any():continue
        f=take(raw,raw.mask[k])
        ref=play(db,f.e,FIXED)
        for pr,years in PERIODS.items():
            emit('mxOwnFirst',group=name,period=pr,mode=k,
                 **stats(f.e,ref,f.mask[k],db.span(*years),ci=False))
    for year in range(2012,2027):
        use=m['strict']
        emit('mxCupYear',year=year,group=name,**stats(e,fixed,use,db.span(year,year),ci=False))


def study(db):
    tr=leadership(db)
    cal=calendar(db.dates)
    up=sector_up(db)
    for weekly in (False,True):
        for confirm in (False,True):
            explore(db,tr,cal,up,weekly,confirm)
