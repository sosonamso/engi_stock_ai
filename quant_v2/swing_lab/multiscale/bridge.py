"""Frozen, broad-universe chart scores transferred to actual B and matched controls."""
import numpy as np
from ..evaluate import emit
from ..data import C
from ..lead.signals import percentiles
from ..lead.risk import STRESS
from ..shortlist import prepare
from ..stages import gated,low_atr
from ..rebuild.book import replay,Strategy
from ..rebuild.validation import circular_sum
from ..joint.accounts import effects
from .market import cohort,Frames,Events,project,queues,account,info,REPEAT,SAMPLES
from .bqueue import snapshot,usable,reorder
from .walk import SPANS
from .measure import band

KEYS=('day','week','blend','dayImage','repeat','ensemble','volume')
METRICS=('net','peer','gap','stress','clip','dist','rankDrift','breaks','peerBreaks','fill','peerFill','unique')


def extend(db,u,top):
    b=snapshot(db,top)
    e=b.subset(usable(db,b,u.cal)&(db.year[b.t]>=2020))
    both=np.union1d(u.e.ix,e.ix)
    a,d=np.searchsorted(both,u.e.ix),np.searchsorted(both,e.ix)
    assert np.all(np.diff(a)>0)
    t,k=db.t[both],db.sid[both]
    p=db.tape[db.lut[t,k],C]
    v=Events(both,t,k,p,t,p,t)
    mask=np.zeros(len(v),bool)
    target=np.zeros((len(v),4),'f4')
    target[a]=u.target
    mask[a]=u.eligible
    assert np.array_equal(v.ix[mask],u.e.ix[u.eligible])
    assert np.array_equal(v.ix[d],e.ix)
    return Frames(v,None,None,target,mask,u.cal),a,d,e


def inference(db,u):
    day=project(db,u,'day','daily').mean(1)
    week=project(db,u,'week','partial').mean(1)
    imgs=project(db,u,'dayImage','daily','image')
    extra=project(db,u,'repeat','daily','image',seeds=REPEAT)
    volume=project(db,u,'volume','daily','volume').mean(1)
    return dict(day=day,week=week,blend=.5*(day+week),dayImage=imgs.mean(1),
                repeat=extra.mean(1),ensemble=np.column_stack([imgs,extra]).mean(1),volume=volume)


def match(controls,liquidity,q):
    """This function never receives any outcomes or next-day observations."""
    order=np.lexsort((-liquidity,-q))
    if len(order)<13:raise ValueError('insufficient controls')
    top=order[:10]
    pool=order[10:]
    ranks=np.column_stack([percentiles(x) for x in controls.T])
    offset=ranks[top,None]-ranks[None,pool]
    d2=(offset**2).mean(2)
    ix=np.argsort(d2,axis=1,kind='stable')[:,:3]
    peers=pool[ix]
    return top,peers,np.sqrt(np.take_along_axis(d2,ix,1)).mean(),np.abs(
        ranks[top].mean(0)-ranks[peers].mean((0,1))).max()


def observations(db,u,scores,span):
    t0,t1=span
    e=u.e
    dates=np.unique(e.t[(e.t>=t0)&(e.t+20<=t1)])
    fill,net,hard,broken=u.cost[20]
    wins=np.clip(net,-.3,.3)
    value=[]
    for t in dates:
        ix=np.arange(*np.searchsorted(e.t,[t,t+1]))
        z=e.ix[ix]
        mom=e.peak[ix]/db.tape[db.lut[t-63,e.sid[ix]],C]-1.
        data=np.column_stack([db.x[z][:,[2,3,20,21,32,44]],mom])
        a=[]
        for r in scores.values():
            top,peers,dist,drift=match(data,data[:,5],r[ix])
            left=ix[top]
            right=ix[peers]
            def delta(x):
                return x[left].mean()-x[right].mean()
            a.append([net[left].mean(),net[right].mean(),delta(net),delta(hard),delta(wins),
                      dist,drift,broken[left].mean(),broken[right].mean(),
                      fill[left].mean(),fill[right].mean(),len(np.unique(right))/100.])
        value.append(a)
    return dates,100*np.asarray(value)


def matched(db,u,scores,period,span):
    dates,value=observations(db,u,scores,span)
    last=u.last[np.searchsorted(u.e.t,dates)]
    for group,include in [('all',np.ones_like(last)),('last',last),('other',~last)]:
        x=value[include]
        block=SAMPLES[group]
        n=len(x)
        z=circular_sum(x[:,:,2],block,4000,8858+n+span[0])/n
        joint,marginal=band(z,x[:,:,2].mean(0))
        for k,r in enumerate(scores):
            s=x[:,k]
            market=db.allowed[dates[include]]
            for gate,ok in [('all',np.ones_like(market)),('active',market),('paused',~market)]:
                if not ok.any():continue
                extras=dict(block=block,interval=marginal[:,k],joint=joint[:,k]) if gate=='all' else {}
                emit('mxPeer',period=period,group=group,gate=gate,mode=r,dates=ok.sum(),
                     wins=(s[ok,2]>0).sum(),**dict(zip(METRICS,s[ok].mean(0))),**extras)


def books(db,plans,period,span,group):
    pairs=[(k,j) for j in (('B','low') if group=='daily' else ('B',))
           for k in plans if k not in ('B',j)]
    for cost in ('strict','hard','delay'):
        records={}
        for k,q in plans.items():
            if group=='daily':
                b=replay(db,Strategy(q),span,STRESS[cost])
            else:
                frame,gate=group.split('_')
                orders=q if gate=='free' else gated(q,db.allowed)
                b=account(db,orders,span,frame,STRESS[cost])
            records[k]=b
            emit('mxBridge',group=group,rule=cost,period=period,mode=k,**info(db,b))
        if cost=='strict':
            x=np.column_stack([np.log1p(b.series()) for b in records.values()])
            for rec in effects(x,b.length,list(records),pairs,60,4000):
                emit('mxBridgeCI',group=group,period=period,block=60,**rec)


def study(db):
    top=prepare(db)
    u=cohort(db)
    panel,a,d,e=extend(db,u,top)
    models=inference(db,panel)
    scores={k:q[a] for k,q in models.items()}
    scores['B']=db.base[u.e.ix]
    scores['low']=-db.x[u.e.ix,32]
    friday=queues(db,u,scores)
    low=low_atr(db,top)
    daily=dict(B=top,low=low)
    for k,q in models.items():
        daily[k]=reorder(top,e,-q[d],low,'trim')
        daily[k+'Low']=reorder(top,e,q[d],low,'lowprofit')
    for period,years in SPANS.items():
        span=db.span(*years)
        matched(db,u,scores,period,span)
        books(db,daily,period,span,'daily')
        for group in ('last_free','last_active','all_free','all_active'):
            books(db,friday,period,span,group)
