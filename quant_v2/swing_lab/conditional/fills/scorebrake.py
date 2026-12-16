"""Risk filters on a previously selected recovery entry. No production alterations."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..features import features
from ..breadth import NORMAL,HARD
from ..outcome import play,STOP
from .score_admit import combine
from .hold_points import dashboard,historical
from .scorevintage import version,INTERVALS
from .execution import plan
from .liquid_scores import flagset,offer
from .liquid_budget import prepare_book,run,MENU
from .contest import bands

REPS=4000
FULL=('all','early','main','2020','2026','prior','recent')
KEYS=('base','full','half','pair','four','mild','mild15','mild25','rise','weak','lift3',
      'med3','med10','shock','both','tame','ma5','intraday4','close4','close6','close8')
CORE=('base','full','pair','four','mild','rise','med3','med10','shock','intraday4','close4','close6','close8')
STOPS={'intraday4':.04,'close4':.04,'close6':.06,'close8':.08}


def safety(db,f):
    a=db.breadth[:,0]
    change=np.diff(a,prepend=a[0])
    press=np.full((db.days,3),np.nan)
    low=np.zeros(db.days,bool)
    for t in np.flatnonzero(db.year>=2019):
        sl=db.sl(t)
        good=f.good[sl]
        assert good.sum()>=10
        press[t]=np.median(db.x[sl,0]),np.median(db.x[sl,1]),np.median(f.atrMove[sl][good])
        low[t]=t>=3 and a[t]>a[t-3:t].min()
    active=db.year>=2019
    assert np.isfinite(press[active]).all()
    p,q,r=press.T
    return dict(mild=a>=.20,mild15=a>=.15,mild25=a>=.25,
        rise=change>0,weak=change<=0,lift3=low,med3=p>-.03,med10=q>-.10,
        shock=r>-1,both=(p>-.03)&(q>-.10),tame=(a>=.20)&(change>0))


def restrict(s,flag):
    """Filter only incremental orders, not R2 or already-held positions."""
    orders=s.q.src.ids
    extra=s.q.extra
    rows=[]
    for t,(b,n,q) in enumerate(s.agenda):
        if b or not q:rows.append((b,n,q));continue
        kept=[v for v in q if not extra[v.j] or flag[orders[v.j]]]
        rows.append((b,n,kept))
    return SimpleNamespace(**{**vars(s),'agenda':rows})


def stop_candidates(z,ref,mode,tag):
    y=ref.src.y
    x=y.start
    rule=HARD if tag=='hard' else NORMAL
    path='adverse' if mode=='intraday4' else 'close'
    new=play(z.db,x,replace(rule,path=path,risk=STOPS[mode]))
    result=combine(y,new,ref.extra)
    np.testing.assert_equal(result.net[~ref.extra],y.net[~ref.extra])
    np.testing.assert_equal(result.end[~ref.extra],y.end[~ref.extra])
    assert np.array_equal(result.start.day,x.day)
    return SimpleNamespace(**{**vars(ref),'src':replace(ref.src,y=result)})


def direct(q,old,alt,span):
    y=old.src.y
    v=alt.src.y
    ids=old.src.ids
    pos={j:w for j,w in q.orders if j in old.alt}
    rows=np.array([np.searchsorted(ids,j) for j in pos],int)
    live=rows[y.fill[rows]]
    matched=live[(y.end[live]>=0)&(y.end[live]<=span[1])&(v.end[live]>=0)&(v.end[live]<=span[1])]
    qty=np.array([pos[ids[j]] for j in matched])
    assert np.all(v.end[matched]<=y.end[matched])
    take=v.end[matched]<y.end[matched]
    cost=y.start.raw[matched]*1.00015*qty
    a=y.net[matched]*100
    b=v.net[matched]*100
    delta=b-a
    affected=take|(np.abs(delta)>1.e-7)
    late=(a>0)&affected
    changed=affected.sum()
    n=len(matched)
    stat=dict(funded=len(live),mature=n,changed=changed,earlier=take.sum())
    if n>=10:stat.update(before=a.mean(),after=b.mean(),effect=delta.mean(),profit=(cost@delta)/1.e8)
    if changed>=10:
        good=delta>1.e-7
        bad=delta<-1.e-7
        stat.update(saved=good.sum(),worse=bad.sum(),wouldGain=late.sum(),
            stop=(v.reason[matched][affected]==STOP).sum(),losses=(v.net[matched][affected]<=-.08).sum(),
            won=delta[good].sum()/changed,missed=-delta[bad].sum()/changed,
            prevented=((a<=-8)&(b>-8)).sum(),created=((a>-8)&(b<=-8)).sum())
    return stat


def evaluate(z,b,orders,filters,p,cal,tag,report=True):
    db=z.db
    span=db.span(*INTERVALS[p])
    base=prepare_book(z,b,orders['four'],span)
    full=cal=='replica' and tag=='regular' and p in FULL
    names=list(KEYS if full else CORE)
    stats={}
    meta=dict(period=p,group=tag,origin=cal)
    for k in names:
        if k in STOPS:timeline=prepare_book(z,b,orders[k],span)
        elif k=='ma5':timeline=restrict(base,~z.f.ma5)
        elif k in filters:timeline=restrict(base,filters[k][db.t])
        else:timeline=base
        q=run(timeline,MENU[k if k in MENU else 'four'])
        stats[k]=q
        v=q.stats
        if report:
            fields=('total','cagr','dd','n','extra','peak','peakSeats','day','tail','atLow','shock20','trade','profit')
            emit('rsBrakeBook',mode=k,**meta,**{key:v[key] for key in fields if key in v})
        if k in STOPS and report:
            emit('rsBrakeSame',mode=k,**meta,**direct(stats['four'],orders['four'],orders[k],span))
    if full and p in ('main','all','early') and report:
        pairs=[(k,'four') for k in names if k!='four']
        pairs+=[(k,'base') for k in names if k!='base']
        pairs=list(dict.fromkeys(pairs))
        x=np.column_stack([np.diff(np.log(r.nav)) for r in stats.values()])
        for metric,item in bands(x,names,pairs,base.duration,60,REPS):
            emit('rsBrakeCI',metric=metric,**meta,**item)
    return stats


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    f=features(db)
    filters=safety(db,f)
    history=[(db.dates[t],db.dates[t+20],int(mon.regime[t]),db.base[db.sl(t)],historical(db,t))
        for t in range(db.days-20) if db.year[t]>=2016]
    for cal in ('replica','grow'):
        z=flagset(db,mon,f,first=2019,points=version(db,mon,history,cal))
        for tag in ('regular','hard'):
            b=plan(db,top,tag).opening
            old=offer(z,'liquid',tag)
            orders={'four':old,**{k:stop_candidates(z,old,k,tag) for k in STOPS}}
            for p in INTERVALS:
                if p not in FULL and (cal!='replica' or tag!='regular'):continue
                evaluate(z,b,orders,filters,p,cal,tag)
