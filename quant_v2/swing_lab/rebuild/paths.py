"""Close-of-signal history only. No symbol identity, industry file or current membership.

The peer set uses residual co-movement up to t-5. Keep the final five days
out of the graph so a current jump cannot create its own apparent peers.
"""
import numpy as np
from score10 import percentiles
from ..data import SEG,O,C,H,L,VOL


def div(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype='f8'),where=np.abs(b)>1.e-10)


def peers(r,features,k=8):
    n=len(r)
    if n<=k:
        return np.zeros_like(features),np.zeros(n)
    a=np.clip(r[:,-65:-5],-.12,.12)
    a-=np.median(a,axis=0)
    a-=a.mean(1,keepdims=True)
    a=div(a,np.linalg.norm(a,axis=1,keepdims=True))
    gram=a@a.T
    np.fill_diagonal(gram,-2.)
    idx=np.argpartition(-gram,k-1,axis=1)[:,:k]
    corr=np.take_along_axis(gram,idx,axis=1)
    w=np.maximum(corr,0)**2
    w=div(w,w.sum(1,keepdims=True))
    return np.einsum('ij,ijk->ik',w,features[idx]),corr.mean(1)


def features(path,graph=True):
    """path is N x 121 x 7, from the same uninterrupted adjusted segment."""
    assert path.shape[1:]==(121,7)
    assert (path[:,:,SEG]==path[:,:1,SEG]).all() and (path[:,0,SEG]>0).all()
    op,cl,hi,lo,v=[path[:,1:,i] for i in (O,C,H,L,VOL)]
    prev=path[:,:-1,C]
    gap=np.log(op/prev)
    day=np.log(cl/op)
    total=gap+day
    loc=div(2*cl-hi-lo,hi-lo)
    arange=np.log(hi/lo)
    danger=np.log(lo/prev)
    rescue=np.log(cl/lo)
    dv=np.diff(np.log(path[:,:,VOL]),axis=1)
    shortfall=(cl<prev)*arange
    result={}
    def tail(a,n):
        return a[:,-n:].sum(1)
    def mean(a,n):
        return a[:,-n:].mean(1)
    def level(a,n):
        return div(tail(a,n),np.sqrt(tail(a*a,n)))
    for n in (3,10,20,60,120):
        result[f'gap{n}']=tail(gap,n)
        result[f'day{n}']=tail(day,n)
        result[f'fight{n}']=tail(gap-day,n)
        result[f'freq{n}']=mean(np.sign(gap)-np.sign(day),n)
        result[f'loc{n}']=mean(loc,n)
        result[f'locRisk{n}']=level(total,n)
        result[f'posGap{n}']=level(gap,n)
        result[f'posDay{n}']=level(day,n)
    for n in (5,20,60):
        sl=slice(-n,None)
        w=v[:,sl]/np.maximum(v[:,sl].sum(1,keepdims=True),1e-8)
        vw=((hi[:,sl]+lo[:,sl]+cl[:,sl])/3*w).sum(1)
        result[f'vwap{n}']=np.log(cl[:,-1]/vw)
        result[f'flow{n}']=(np.sign(day[:,sl])*w).sum(1)
        result[f'absorbed{n}']=(loc[:,sl]*w).sum(1)
        result[f'pressure{n}']=div(tail(shortfall,n),tail(arange,n))
        result[f'disp{n}']=np.std(gap[:,sl],axis=1)-np.std(day[:,sl],axis=1)
        result[f'activity{n}']=np.max(w,axis=1)
        result[f'volpull{n}']=(dv[:,sl]*np.sign(total[:,sl])).mean(1)
        result[f'wick{n}']=tail(rescue,n)-tail(arange,n)*.5
        result[f'reject{n}']=np.mean((gap[:,sl]>0)&(day[:,sl]<0),axis=1)
        result[f'recover{n}']=np.mean((gap[:,sl]<0)&(day[:,sl]>0),axis=1)
        result[f'downside{n}']=np.min(danger[:,sl],axis=1)
    shock=total[:,-5:].argmin(1)-5
    i=np.arange(len(op))
    result['recency']=shock
    result['washVolume']=dv[i,shock]
    result['washBounce']=rescue[i,shock]
    result['washClose']=loc[i,shock]
    result['sinceWash']=np.log(cl[:,-1]/cl[i,shock])
    result['gapRun']=tail(np.sign(gap),5)*tail(gap,5)
    result['flip']=tail(day*(gap<0),10)
    result['amihudChange']=div(mean(np.abs(total)/v,5),mean(np.abs(total)/v,60))
    path_count=len(result)
    if graph:
        recent=dict(r1=total[:,-1],r3=tail(total,3),r5=tail(total,5),
                    r20=tail(total,20),r60=tail(total,60),skip=tail(total,60)-tail(total,5),
                    g5=tail(gap,5),g20=tail(gap,20),d5=tail(day,5),d20=tail(day,20),
                    vol=np.log(mean(v,5)/mean(v,30)),loc=tail(loc,5))
        score=np.column_stack(list(recent.values()))
        near,similar=peers(total,score)
        result['near']=similar
        vol=np.maximum(.01,np.std(total[:,-65:-5],axis=1))
        for j,k in enumerate(recent):
            rel=score[:,j]-near[:,j]
            result['peer_'+k]=near[:,j]
            result['rel_'+k]=rel
            if j<6:
                result['distance_'+k]=rel/vol
                result['lag_'+k]=np.minimum(rel,0)*np.maximum(near[:,j],0)
    m=np.column_stack(list(result.values()))
    assert np.isfinite(m).all()
    return m,tuple(result),path_count


def close_inputs(db,t,graph=True):
    sl=db.sl(t)
    sid=db.sid[sl]
    assert t>=120
    bars=db.tape[db.lut[t-120:t+1,sid].T]
    x,names,n=features(bars,graph)
    return percentiles(x),names,n
