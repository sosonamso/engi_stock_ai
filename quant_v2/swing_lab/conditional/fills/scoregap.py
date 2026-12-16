"""Does a blank point following a high carry information beyond the market day?

Exploratory only. High-score and recovery-signal concentration are known.
No directions for the watchlist. Excludes former and current highs from peers.
"""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..ledger import feed,simulate
from ..orders import execute,Bid
from ..breadth import NORMAL,HARD
from ..outcome import play
from .execution import plan,recovery_arms
from .hold_points import dashboard,historical
from .scorevintage import version,INTERVALS
from .missing import peers
from .contest import bands

REPS=4000
TESTS=('blank','same','zone','wake','rise')
PERIODS=('early','main','all','prior','2026')
VARIANTS=('replica','grow','rolling')


def signals(db,mon,pt):
    i=np.flatnonzero(db.year[db.t]>=2019)
    t=db.t[i]
    prev=np.where(t>0,mon.index[db.lut[t-1,db.sid[i]]],-1)
    high=(prev>=0)&(pt[np.maximum(prev,0)]>=90)
    a=high&(pt[i]<0)
    s=mon.regime[t]
    zone=high&(s==3)
    wake=high&db.allowed[t]&~db.allowed[np.maximum(0,t-1)]
    rise=high&(db.breadth[t,0]>db.breadth[np.maximum(0,t-1),0])
    return SimpleNamespace(db=db,i=i,t=t,prior=high,exclude=high|(pt[i]>=90),missing=pt[i]<0,
          tests=dict(blank=a,same=a,zone=zone,wake=wake,rise=rise))


def matching(s,key):
    """Weighted three-neighbour outcomes and unique comparison queue.
    No future quote or fill changes candidate membership.
    """
    db=s.db
    signal=s.tests[key]
    chosen=np.flatnonzero(signal)
    targets=[]
    leaders=[]
    controls=[]
    strict=[]
    d=np.flatnonzero(np.r_[True,np.diff(s.t[chosen])!=0,True]) if len(chosen) else []
    for l,r in zip(d,d[1:]):
        date=s.t[chosen[l]]
        sl=db.sl(date)
        a=sl.start-s.i[0]
        b=sl.stop-s.i[0]
        valid=~s.exclude[a:b]
        if key=='same':valid&=s.missing[a:b]
        others=np.flatnonzero(valid)
        if len(others)<3:continue
        pick=chosen[l:r]-a
        pick=pick[np.argsort(-db.x[sl,44][pick],kind='stable')]
        ret=db.x[sl,1:3]
        used=set()
        for j,(level,pool) in zip(pick,peers(db,date,pick,others),strict=True):
            delta=ret[pool]-ret[j]
            idx=pool[np.argsort(delta[:,0]**2+.25*delta[:,1]**2,kind='stable')]
            targets.append(j+a)
            controls.append(idx[:3]+a)
            strict.append(level==0)
            k=next((int(x) for x in idx if x not in used),None)
            if k is None:continue
            used.add(k)
            leaders.append((j+a,k+a))
    t=np.asarray(targets,int)
    near=np.array(controls,int).reshape(-1,3)
    lead,shadow=np.array(leaders,int).reshape(-1,2).T
    assert np.all(s.t[t,None]==s.t[near]) and not np.any(s.exclude[near])
    assert len(set(shadow))==len(shadow) and np.all(s.t[lead]==s.t[shadow])
    if key=='same':assert np.all(s.missing[near])
    return SimpleNamespace(raw=chosen,t=t,near=near,strict=np.asarray(strict,bool),order=lead,control=shadow)


def collapse(t,v,pair,exclude=0):
    if len(t)==0:return dict(n=0,dates=0)
    _,days,count=np.unique(t,return_inverse=True,return_counts=True)
    keep=np.argsort(-count,kind='stable')[exclude:]
    m=np.isin(days,keep)
    out=dict(n=m.sum(),dates=len(keep))
    if m.sum()<10:return out
    k=count[keep]
    share=k/k.sum()
    def daily(z):return np.bincount(days,weights=z)[keep]/k
    a,b=daily(v),daily(pair)
    w=a-b
    diff=(v-pair)[m]
    out.update(largest=share.max()*100,effective=1/np.sum(share**2),
        mean=v[m].mean(),other=pair[m].mean(),edge=diff.mean(),ownDate=a.mean(),
        peerDate=b.mean(),deltaDate=w.mean(),better=(w>0).sum(),positive=(a>0).sum(),
        win=100*np.mean(v[m]>0))
    if len(keep)>=3:
        omit=(diff.sum()-w*k)/(k.sum()-k)
        out.update(worst=omit.min(),best=omit.max())
    return out


def diagnose(s,q,key,name,term,p,origin):
    db=s.db
    a,b=db.span(*INTERVALS[p])
    eligible=(s.t>=a)&(s.t+term<=b)
    take=eligible[q.t]
    base=q.t[take]
    fund=eligible[q.raw]
    known=np.array([not ('20261123'<=db.dates[t]<='20261130') for t in s.t[base]],bool)
    meta=dict(origin=origin,period=p,signal=key,horizon=term)
    ix=s.i[q.t[take]]
    used=name.start.ix
    i=np.searchsorted(used,ix)
    near=np.searchsorted(used,s.i[q.near[take]])
    assert np.array_equal(ix,used[i]) and np.array_equal(s.i[q.near[take]],used[near])
    own=100*name.net[i]
    other=100*name.net[near].mean(1)
    when=s.t[base]
    full=collapse(when,own,other)
    # Recreate the 160 submissions reported earlier, including unfilled.
    emit('rsGapOrder',**meta,orders=fund.sum(),fills=name.fill[i].sum(),strict=q.strict[take].sum(),
          selected=eligible[q.order].sum(),full=full,ex1=collapse(when,own,other,1),
          ex2=collapse(when,own,other,2),exWeek=collapse(when[known],own[known],other[known]))


def instrument(s,q,y,control,cut):
    a=q.control if control else q.order
    key=s.i[a]
    if cut:
        known=np.array([not ('20261123'<=s.db.dates[t]<='20261130') for t in s.t[a]],bool)
        key=key[known]
    p=y.start.ix
    j=np.searchsorted(p,key)
    assert np.array_equal(p[j],key)
    mask=np.zeros(len(p),bool)
    order=np.zeros(len(p))
    mask[j]=True
    order[j]=np.arange(len(j))
    return feed(s.db,y,'gap',mask=mask,sort=order,cap=.05,daily=2,seats=2)


def account(s,b,r,arms,p,origin,tag,h):
    db=s.db
    span=db.span(*INTERVALS[p])
    meta=dict(origin=origin,period=p,group=tag,horizon=h)
    paths={}
    for k,v in arms.items():
        # R2, then the newly funded slot(s), then the original B offers.
        # A separate fast-recovery signal never consumes a slot on an
        # R2 signal day. Do not infer R2 fills during the previous evening.
        if v:v=replace(v,queue=[[] if first else row for first,row in zip(r.queue,v.queue,strict=True)])
        books=[r,v,b] if v else [r,b]
        result=simulate(db,books,span)
        assert not result.checks['unresolved']
        m=result.metrics()
        counts=result.checks['counts']
        fields={z:m[z] for z in ('n','cagr','total','dd','win','exposure')}
        emit('rsGapBook',**meta,mode=k,**fields,extra=counts.get('gap',0),
             signals=result.checks['submitted'].get('gap',0),r=counts.get(r.tag,0),b=counts.get(b.tag,0))
        paths[k]=np.log1p(result.series())
    if p not in ('main','all') or origin!='replica' or tag!='regular':return
    cols=list(arms)
    pairs=[(k,'base') for k in cols if k!='base']+[(k,'other'+k) for k in TESTS if k!='same']
    x=np.column_stack(list(paths.values()))
    for metric,row in bands(x,cols,pairs,result.length,60,REPS):
        emit('rsGapCI',**meta,metric=metric,**row)


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    r={k:replace(arm,daily=2) for k,arm in recovery_arms(db).items()}
    history=[(db.dates[t],db.dates[t+20],int(mon.regime[t]),db.base[db.sl(t)],historical(db,t))
        for t in range(db.days-20) if db.year[t]>=2016]
    for origin in VARIANTS:
        pt=version(db,mon,history,origin)
        s=signals(db,mon,pt)
        refs={k:matching(s,k) for k in TESTS}
        need=np.unique(np.concatenate([np.r_[q.raw,q.near.ravel(),q.control] for q in refs.values()]))
        if not len(need):continue
        for tag,terms in [('regular',NORMAL),('hard',HARD)]:
            if origin!='replica' and tag!='regular':continue
            b=plan(db,top,tag).opening
            x=execute(db,s.i[need],Bid('open',slip=terms.slip))
            for h in (5,10):
                y=play(db,x,replace(terms,hold=h,recovery=''))
                arms={'base':None}
                for key,q in refs.items():
                    if tag=='regular':
                        for p in PERIODS:diagnose(s,q,key,y,h,p,origin)
                    if key=='same':continue
                    arms[key]=instrument(s,q,y,False,False)
                    arms['other'+key]=instrument(s,q,y,True,False)
                    if key=='blank':arms['outside']=instrument(s,q,y,False,True)
                for p in PERIODS:
                    if p not in ('all','main','early') and (tag!='regular' or origin!='replica'):continue
                    account(s,b,r[tag],arms,p,origin,tag,h)
