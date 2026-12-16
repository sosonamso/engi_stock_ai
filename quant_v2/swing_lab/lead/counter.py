"""Same-day, same-industry benchmarks with yesterday's weights and unfilled orders."""
from dataclasses import replace
import numpy as np
from ..data import H
from ..evaluate import emit
from ..pullback.outcomes import play,PRIMARY
from ..pullback.events import Events
from ..rebuild.validation import circular_sum
from .signals import percentiles
from .explain import costlier

FIXED=replace(PRIMARY,reclaim=False)
CONTROLS=('peer','similar','market','B')


def refer(db,tr,sector,top,e):
    """One contiguous eligible cross-section per decision. No future bars."""
    origins=[]
    indices=[]
    masks=[]
    for j,ix in enumerate(e.ix):
        t=e.t[j]
        sl=db.sl(t)
        r=np.arange(sl.start,sl.stop)
        assert db.t[ix]==t and sector[ix]>=0
        other=r!=ix
        peer=(sector[r]==sector[ix]) & other
        assert peer.sum()>=4
        point=np.column_stack([percentiles(v) for v in
                (db.x[r,32],db.x[r,44],tr.score[r],db.x[r,2])])
        dist=((point-point[ix-sl.start])**2).sum(1)
        shortlist=np.argsort(np.where(peer,dist,np.inf),kind='stable')[:3]
        nearest=np.zeros(len(r),bool)
        nearest[shortlist]=True
        assert (peer[shortlist]).all()
        masks.append(np.column_stack([peer,nearest,other,other&np.isin(r,top[t])]))
        indices.append(r)
        origins.extend([j]*len(r))
    idx=np.concatenate(indices)
    mask=np.concatenate(masks)
    owner=np.array(origins)
    t=db.t[idx]
    k=db.sid[idx]
    start=e.origin[owner]
    age=t-start
    assert (age>=2).all() and (age<=15).all()
    hi=np.full(len(t),-np.inf)
    td=np.zeros(len(t),int)
    for i in range(16):
        y=t-i
        px=db.tape[db.lut[y,k],H]
        use=(px>=hi)&(i<=age)
        hi[use]=px[use]
        td[use]=y[use]
    same=e.ix[owner]==idx
    assert same.sum()==len(e)
    np.testing.assert_allclose(hi[same],e.peak)
    assert not mask[same].any()
    return Events(idx,t,k,hi,td,np.zeros_like(hi),start),owner,mask


def unit(out):
    return np.column_stack([np.where(out.fill,out.net,0.),out.fill&out.hit,out.fill])


def basket(weights,returns,owner,n):
    use=weights.astype(float)
    raw=np.zeros((n,4))
    np.add.at(raw,owner,np.column_stack([use[:,None]*returns,use]))
    return raw[:,:3]/np.maximum(raw[:,3:],1.),raw[:,3]


def difference(e,span,select,signal,other,count):
    a,b=span
    valid=select & (e.t>=a) & (e.t+10<=b) & (count>0)
    n=valid.sum()
    if not n:
        return dict(n=0)
    left,right=signal[valid],other[valid]
    d=left-right
    t=e.t[valid]
    z=np.zeros((b-a+1,4))
    np.add.at(z,t-a,np.column_stack([np.ones(len(t)),d]))
    v=dict(n=n,dates=(z[:,0]>0).sum(),names=count[valid].mean(),ours=left.mean(0)*100,
           other=right.mean(0)*100,diff=d.mean(0)*100,
           beat=(d[:,0]>1.e-10).sum(),lose=(d[:,0]<-1.e-10).sum())
    for k in (20,60):
        draw=circular_sum(z,k,5000,2712+a+k)
        m=draw[:,0]>0
        if m.mean()>.90:
            v['ci'+str(k)]=np.percentile(draw[m,1:]*100/draw[m,:1],[2.5,97.5],axis=0)
    return v


def comparisons(db,tr,sector,top,e,groups,spans):
    ref,owner,mask=refer(db,tr,sector,top,e)
    cases={'fixed':FIXED,'peak':PRIMARY,'hard':costlier(FIXED),
           'hold':replace(FIXED,stop=.99,gain=100.)}
    for case,rule in cases.items():
        u=play(db,e,rule)
        z=play(db,ref,rule)
        # The reference panel deliberately includes self for the alignment check.
        same=e.ix[owner]==ref.ix
        np.testing.assert_allclose(u.net,z.net[same],equal_nan=True)
        assert not (case=='hold' and (u.hit.any() or z.hit.any()))
        for i,mode in enumerate(CONTROLS):
            v,n=basket(mask[:,i],unit(z),owner,len(e))
            for name,take in groups.items():
                for period,span in spans.items():
                    if name!='core' and period in ('full','vintage'):
                        continue
                    if period in ('pre','vintage','since') and mode not in ('peer','similar'):
                        continue
                    emit('ldCounter',group=name,period=period,mode=mode,case=case,
                         **difference(e,span,take,unit(u),v,n))
