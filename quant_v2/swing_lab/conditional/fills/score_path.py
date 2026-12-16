"""Decision-close cohorts and reference orders without capacity limits."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ...evaluate import emit
from ...rebuild.validation import circular_sum
from ..orders import Bid,execute
from ..outcome import play,BREAK
from ..breadth import NORMAL
from .execution import rise
from .missing import peers
from .score_tape import distances,tail,HORIZONS

REPS=4000
PRIMARY=('high','exact','once','off','reset','drop')
DETAIL=PRIMARY+('again','new5','topHigh','on','lower','beforeDown','up','after')
WIDE=('all','top','mid','baseOff','missing')
BLOCK=60


def group(a,p,full=False):
    keys=DETAIL if p in ('main','2026') else PRIMARY if not p.isdigit() else ('high','reset','drop')
    return keys+(WIDE if full and p in ('main','2026') else ())


def describe(a):
    # T to 1, T to 2 have separate denominators and never require 20 labels.
    d=distances(a.db,a.t,a.k)
    for p,(first,last) in a.spans.items():
        keep=(a.t>=first)&(a.t+1<=last)
        for name in group(a,p,True):
            valid=a.sets[name]&keep
            s=valid&np.isfinite(d['oc'])
            q=s&(a.t+2<=last)&np.isfinite(d['next'])
            row=dict(n=s.sum(),eligible=valid.sum(),days=len(np.unique(a.t[s])),
                     issuers=len(np.unique(a.k[s])),second=q.sum())
            if s.sum()>=10:
                cc=d['cc'][s]
                oc=d['oc'][s]
                row.update({k+'Mean':v[s].mean() for k,v in d.items() if k not in ('next','total')})
                row.update({k+'8':tail(v[s]) for k,v in d.items() if k not in ('next','total')})
                row.update(both8=((cc>=8-1.e-8)&(oc>=8-1.e-8)).sum(),
                    cc8Loss=((cc>=8-1.e-8)&(oc<0)).sum(),cc8Limit=((cc>=8-1.e-8)&(d['gap'][s]>=5)).sum(),
                    loss8=(oc<=-8+1.e-8).sum(),loss4=(oc<=-4+1.e-8).sum(),down4=(d['ol'][s]<=-4+1.e-8).sum(),
                    win=100*(oc>0).mean(),median=np.median(oc))
            if q.sum()>=10:
                row.update(next8=tail(d['next'][q]),total8=tail(d['total'][q]),
                  nextMean=d['next'][q].mean(),totalMean=d['total'][q].mean())
            emit('rsJump',period=p,group=name,**row)


def matching(a):
    """All controls are selected before considering future fills.

    For a high at T exclude all contemporaneous highs. When testing the
    response to a *previous* high, exclude previous and current highs.
    Since both targets can coexist, after-high is diagnostic only:
    for repeated highs we use the stricter exclusion for after, never
    substitute the repeat's ordinary controls.
    """
    d=a.db
    ret=d.x[a.i,1:3]
    prev=a.sets['after']
    now=a.sets['high']
    union=prev|now
    parts=[]
    start=np.flatnonzero(np.r_[True,a.t[1:]!=a.t[:-1],True])
    for l,r in zip(start[:-1],start[1:]):
        if not union[l:r].any():continue
        t=a.t[l]
        assert d.ptr[t]==a.i[l] and d.ptr[t+1]==a.i[r-1]+1
        for tag,signal,exclude in [('current',now,now),('prior',prev,union)]:
            chosen=np.flatnonzero(signal[l:r])
            if not len(chosen):continue
            other=np.flatnonzero(~exclude[l:r])
            if len(other)<3:continue
            for j,(level,pool) in zip(chosen,peers(d,t,chosen,other),strict=True):
                neighborhood=l+pool
                delta=ret[neighborhood]-ret[l+j]
                dist=delta[:,0]**2+.25*delta[:,1]**2
                closest=neighborhood[np.argsort(dist,kind='stable')[:3]]
                parts.append((l+j,level,neighborhood,closest,tag=='prior'))
    i=np.array([p[0] for p in parts],int)
    level=np.array([p[1] for p in parts],int)
    prior=np.array([p[4] for p in parts],bool)
    if not len(i):raise ValueError('no pairs')
    length=np.array([len(p[2]) for p in parts])
    first=np.cumsum(length)-length
    full=np.concatenate([p[2] for p in parts])
    near=np.vstack([p[3] for p in parts])
    assert np.array_equal(np.repeat(a.t[i],length),a.t[full])
    assert not np.any(now[full]) and not np.any(prev[near[prior]])
    assert np.all(i[:,None]!=near)
    return SimpleNamespace(i=i,t=a.t[i],level=level,prior=prior,blocks=first,full=full,
        size=length,near=near,skipped=int(now.sum()+prev.sum()-len(i)))


def controls(m,y):
    return np.add.reduceat(y[m.full],m.blocks)/m.size,y[m.near].mean(1)


def arm(db,i,tag):
    if tag=='start':return execute(db,i,Bid('open'))
    if tag!='breakout':raise ValueError('entry')
    b=Bid('plus1')
    return rise(SimpleNamespace(base=execute(db,i,b),db=db,bid=b))


def profile(db,i,tag):
    """Run orders in chunks to bound peak memory; emit profits in percentage units."""
    n=len(i)
    q=SimpleNamespace(fill=np.zeros(n,bool),late=np.zeros(n,bool),pnl={},broken={})
    q.pnl={h:np.zeros(n) for h in HORIZONS}
    q.broken={h:np.zeros(n,bool) for h in HORIZONS}
    for start in range(0,n,100000):
        sl=slice(start,min(start+100000,n))
        x=arm(db,i[sl],tag)
        q.fill[sl]=x.fill
        q.late[sl]=x.late
        for h in HORIZONS:
            y=play(db,x,replace(NORMAL,hold=h,recovery=''))
            ok=x.fill&(x.t+h<db.days)
            assert np.all((y.end[ok]>=x.t[ok]+1)&(y.end[ok]<=x.t[ok]+h))
            q.pnl[h][sl]=100*y.net
            q.broken[h][sl]=y.reason==BREAK
    return q


def sample(q,h,ix,t,k):
    filled=ix[q.fill[ix]]
    row=dict(orders=len(ix),dates=len(np.unique(t[ix])),names=len(np.unique(k[ix])),
       n=len(filled),intraday=q.late[ix].sum(),broken=q.broken[h][ix].sum())
    if len(filled)<10:return row
    y=q.pnl[h][filled]
    win=y>0
    row.update(fillPct=100*len(filled)/len(ix),net=y.mean(),order=q.pnl[h][ix].mean(),
       median=np.median(y),win=100*win.mean(),eight=tail(y),loss8=(y<=-8).sum(),
       loss4=(y<=-4).sum(),fifth=np.percentile(y,5),high=np.percentile(y,95),
       gain=y[win].mean() if win.any() else None,loss=y[~win].mean() if (~win).any() else None)
    return row


def cluster(t,k,y,peer,near,span,boot=True):
    """Identical starting dates and number of recommendations in both arms.
    The estimand is per recommended order, including no fills as zero.
    """
    a,b=span
    n=b-a+1
    raw=np.column_stack([y,peer,near,(y>=8)*100,np.ones(len(y))])
    days=np.zeros((n,raw.shape[1]))
    np.add.at(days,t-a,raw)
    chosen=days[:,4]>0
    ndate=chosen.sum()
    fresh=np.flatnonzero(np.diff(np.r_[False,chosen].astype(int))>0)
    agg=np.add.reduceat(days,fresh,axis=0) if len(fresh) else days[chosen]
    assert np.all(agg[:,4]>0) and np.allclose(agg.sum(0),raw.sum(0))
    _,weight=np.unique(k,return_counts=True)
    row=dict(n=len(y),dates=ndate,issuers=len(weight),runs=len(fresh))
    if len(y)<10:return row
    excess=y-peer
    total=days[:,0]-days[:,1]
    row.update(own=y.mean(),control=peer.mean(),near=near.mean(),
       diff=excess.mean(),nearDiff=(y-near).mean(),median=np.median(excess),
       dayOwn=(days[chosen,0]/days[chosen,4]).mean(),dayDiff=(total[chosen]/days[chosen,4]).mean(),
       episodeDiff=((agg[:,0]-agg[:,1])/agg[:,4]).mean(),issuerPct=100*weight.max()/len(y),
       dayPct=100*days[:,4].max()/len(y),beat=100*(total[chosen]>0).mean(),
       runPct=100*agg[:,4].max()/len(y),multi=100*weight[weight>1].sum()/len(y),
       issuerEqual=np.mean(np.bincount(k,weights=excess)[np.unique(k)]/weight))
    thirds=np.argsort(total)[::-1][:3]
    for width in (1,3):
        den=len(y)-days[thirds[:width],4].sum()
        if den>=10:row['without'+str(width)]=(excess.sum()-total[thirds[:width]].sum())/den
    if not boot or ndate<5 or n<BLOCK:return row
    sims=circular_sum(days,BLOCK,REPS,221023+n)
    take=sims[:,4]>0
    row.update(defined=100*take.mean())
    if take.mean()>=.95:
        v=sims[take,:4]/sims[take,4,None]
        delta=v[:,0]-v[:,1]
        row.update(ciOwn=np.percentile(v[:,0],[2.5,97.5]),ci=np.percentile(delta,[2.5,97.5]),
           ciNear=np.percentile(v[:,0]-v[:,2],[2.5,97.5]),positive=100*(delta>0).mean())
    return row


def pairs(a,m,tag):
    d=a.db
    q=profile(d,a.i,tag)
    for h in HORIZONS:
        y=q.pnl[h]
        full,near=controls(m,y)
        fill,_=controls(m,q.fill.astype(float))
        plus,plusNear=controls(m,(y>=8).astype(float))
        for p,span in a.spans.items():
            first,last=span
            if p.isdigit() and p!='2026' and h not in (1,5):continue
            valid=(a.t>=first)&(a.t+h<=last)
            for name in group(a,p,True):
                if name not in PRIMARY and h not in (1,5):continue
                raw=np.flatnonzero(valid&a.sets[name])
                out=sample(q,h,raw,a.t,a.k)
                emit('rsPointOrder',period=p,group=name,entry=tag,horizon=h,**out)
                if name in WIDE:continue
                earlier=name in ('lower','reset','drop','after')
                select=(m.prior==earlier)&a.sets[name][m.i]&valid[m.i]
                for mode,match in [('pooled',select),('strict',select&(m.level==0))]:
                    if mode=='strict' and (name not in PRIMARY or p not in ('main','2026','before','middle')):continue
                    ii=m.i[match]
                    row=cluster(a.t[ii],a.k[ii],y[ii],full[match],near[match],span,
                        boot=(name in PRIMARY and (h in (1,5) or p in ('main','2026'))))
                    if len(ii)>=10:
                        row.update(peer8=100*plus[match].mean(),near8=100*plusNear[match].mean(),
                           eight=100*(y[ii]>=8).mean(),peerFill=100*fill[match].mean(),
                           targetFill=100*q.fill[ii].mean(),meanPeers=m.size[match].mean())
                    levels=np.bincount(m.level[match],minlength=4).tolist()
                    assert len(ii)<=len(raw)
                    emit('rsPointPeer',period=p,group=name,entry=tag,horizon=h,mode=mode,
                         levels=levels,total=len(raw),**row)
    return q
