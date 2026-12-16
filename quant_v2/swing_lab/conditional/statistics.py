"""Calendar-paired, opportunity-denominator and issue concentration statistics."""
from functools import lru_cache
import numpy as np
from ..evaluate import emit
from ..multiscale.measure import band
from .outcome import HIT,STOP,BREAK,RECOVER,TIME

ERAS=dict(test=(2024,2026),prior=(2020,2023),since=(2020,2026),vintage=(2012,2019),whole=(2012,2026))
COMM=dict(middle=('20210101','20251231'),before26=('20200101','20251231'),recent25=('20240101','20251231'),
          early=('20120101','20151231'),origin=('20130101','20151231'),
          longAll=('20120101','20261214'),post=('20150615','20151231'),ai=('20190101','20261214'),main=('20220101','20261214'),reports=('20210401','20261214'),theme=('20260504','20261214'),flow=('20221111','20261214'),hist=('20160101','20251231'),follow=('20260101','20261031'),
          old=('20160101','20191231'),prior=('20200101','20231231'),
          test=('20240101','20261214'),since=('20200101','20261214'),all=('20160101','20261214'))


def period(db,p):
    if p in ERAS:return db.span(*ERAS[p])
    a,b=COMM[p] if isinstance(p,str) else p
    return int(np.searchsorted(db.dates,a)),int(np.searchsorted(db.dates,b,side='right'))-1


def stats(y,mask,brief=False):
    x=y.start
    use=mask&x.fill
    n=int(use.sum())
    total=int(mask.sum())
    res=dict(orders=total,n=n,dates=len(np.unique(x.t[use])),
             issuers=len(np.unique(x.sid[use])),late=x.late[use].sum(),opening=x.atgap[use].sum(),
             resting=x.rested[use].sum(),ambiguous=y.unknown[use].sum(),ties=y.tie[use].sum(),
             canceled={k:(x.cancel[mask]==k).sum() for k in np.unique(x.cancel[mask]) if k})
    assert sum(res['canceled'].values())+n==total
    if n<10:return res
    amount=y.net[use]*100
    assert (y.reason[use]!=0).all()
    pos=amount>0
    days=np.bincount(x.t[use])
    avg=amount.mean()
    res.update(win=100.*pos.mean(),ev=avg,order=amount.sum()/total,
               profit=amount[pos].mean() if pos.any() else None,
               loss=-amount[~pos].mean() if (~pos).any() else None,
               hits=y.hit[use].sum(),hit=100*y.hit[use].mean(),filled=n*100./total,
               stop=(y.reason[use]==STOP).sum(),recovery=(y.reason[use]==RECOVER).sum(),
               broken=(y.reason[use]==BREAK).sum(),expiry=(y.reason[use]==TIME).sum(),
               hold=(y.end[use]-x.day[use]+1).mean(),wait=(x.day[use]-x.t[use]).mean(),
               gap=y.gap[use].sum(),lock=y.locked[use].sum(),median=np.median(amount),
               price=100*(x.raw[use]/x.base[use]-1).mean())
    if brief:return res
    groups,count=np.unique(x.sid[use],return_inverse=True)
    net=np.bincount(count,weights=amount)
    exclude=np.isin(count,net.argsort()[-5:])
    m=days>0
    res.update(trim=np.sort(amount)[:-min(5,n//5)].mean(),ex5=amount[~exclude].mean() if not exclude.all() else None,
               pf=amount[pos].sum()/(-amount[~pos].sum()) if amount[~pos].sum()<0 else None,
               perday=(np.bincount(x.t[use],weights=amount)[m]/days[m]).mean(),
               tail=np.sort(amount)[:max(1,n//20)].mean(),worst=amount.min(),
               heavy=days.max(),risk=100*y.stop[use].mean(),fine=(amount<=-8.).sum())
    return res


@lru_cache(maxsize=2)
def weights(n,step,reps=3000):
    """Counts of each sampled month/day in common circular bootstrap draws."""
    rng=np.random.default_rng(97311+n+step)
    bank=np.empty((reps,n))
    for t in range(0,reps,200):
        r=min(200,reps-t)
        z=rng.integers(0,n,(r,(n+step-1)//step))
        j=((z[:,:,None]+np.arange(step))%n).reshape(r,-1)[:,:n]
        bank[t:t+r]=np.bincount((j+np.arange(r)[:,None]*n).ravel(),minlength=n*r).reshape(r,n)
    return bank


def pair(span,t,net,fill,win,tags,ctrl,blocks=(20,60)):
    a,b=span
    if len(t)<20:return {}
    m=net.shape[1]
    x=np.zeros((b-a+1,1+3*m))
    np.add.at(x,t-a,np.column_stack([np.ones(len(t)),net*100,fill,win*100]))
    j=tags.index(ctrl)
    means=100*net.mean(axis=0)
    delta=means-means[j]
    out={k:dict(control=ctrl,delta=d) for k,d in zip(tags,delta)}
    for q in blocks:
        sam=weights(len(x),q)@x
        kept=sam[sam[:,0]>0]
        if len(kept)<.90*len(sam):continue
        sums,fills,wins=np.split(kept[:,1:],3,axis=1)
        z=sums/kept[:,:1]
        joint,raw=band(z-z[:,j:j+1],delta)
        order=np.percentile(z,[2.5,97.5],axis=0)
        for i,k in enumerate(tags):
            item=dict(joint=joint[:,i],paired=raw[:,i],order=order[:,i])
            count=fills[:,i]>0
            if count.mean()>=.95 and fill[:,i].sum()>=10:
                item['ev']=np.percentile(sums[count,i]/fills[count,i],[2.5,97.5])
                item['win']=np.percentile(wins[count,i]/fills[count,i],[2.5,97.5])
            out[k]['d'+str(q)]=item
    return out


def audit(db,suite,periods,study,group='all',mask=None,control='open',lag=None,
          ci=True,brief=False,blocks=(20,60),kind='rsEvent',**meta):
    tags=list(suite)
    anchor=suite[tags[0]]
    t=anchor.t
    if mask is None:mask=np.ones(len(t),bool)
    horizon=max(u.duration for u in suite.values())
    if lag is None:lag=horizon
    assert lag>=horizon
    for v in suite.values():
        assert np.array_equal(anchor.start.ix,v.start.ix)
    for p in periods:
        a,b=span=period(db,p)
        valid=(t>=a)&(t+lag<=b)&mask
        if valid.sum()<10:continue
        records={k:stats(y,valid,brief) for k,y in suite.items()}
        keys=[k for k in tags if records[k]['n']>=10]
        if ci and control in keys:
            net,filled=[np.column_stack([getattr(suite[k],name)[valid] for k in keys]) for name in ('net','fill')]
            details=pair(span,t[valid],net,filled,net>0,keys,control,blocks)
            for k in details:records[k].update(details[k])
        for k,v in records.items():
            emit(kind,study=study,group=group,period=p,mode=k,lag=lag,**meta,**v)
