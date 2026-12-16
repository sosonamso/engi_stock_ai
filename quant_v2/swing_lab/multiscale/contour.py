"""Can pixels identify bottom dwell time after removing geometry shortcuts?"""
import numpy as np
from ..data import O,C,H,L,VOL
from ..lead.signals import leadership
from ..evaluate import emit
from ..pullback.model import scores
from ..pullback.metrics import auc
from ..pullback.outcomes import play
from .bars import calendar
from .cup import scan,take
from .pixels import pictures,raster,scramble,learn_image
from .recognize import result,BLOCKS,Blocks,TASKS
from .walk import train,forecasts,FIXED,TIME,seal
from .measure import compare,stats,band
from ..rebuild.validation import circular_sum


def crop(db,cups,width=64):
    """Each output column represents one contiguous block, or one original
    candle where a shorter history has to be repeated. No trough anchor.
    """
    e=cups.e
    a=e.t-cups.geometry['left']
    b=e.t-cups.geometry['right']
    length=b-a+1
    assert np.all((length>=31)&(length<=121)&(b<e.t))
    edge=a[:,None]+np.arange(width+1)*length[:,None]//width
    start=edge[:,:-1]
    stop=np.maximum(start,edge[:,1:]-1)
    k=e.sid[:,None]
    left=db.tape[db.lut[start,k]]
    right=db.tape[db.lut[stop,k]]
    assert (stop-start<=1).all()
    np.testing.assert_array_equal(stop[:,-1],b)
    # A 30–120 session rim gap fits 64 buckets, each has 1–2 bars.
    return np.stack([left[:,:,O],right[:,:,C],np.maximum(left[:,:,H],right[:,:,H]),
                     np.minimum(left[:,:,L],right[:,:,L]),.5*(left[:,:,VOL]+right[:,:,VOL]),
                     stop-start+1],axis=2)


def simulated(n,seed):
    """No real labels or examples. Duration, depth and volume have identical
    distributions in both classes. Only the curvature exponent differs.
    """
    rng=np.random.default_rng(seed)
    y=rng.integers(2,size=n).astype(bool)
    mid=rng.uniform(.27,.73,(n,1))
    x=np.linspace(0,1,64)[None,:]
    distance=np.where(x<=mid,(mid-x)/mid,(x-mid)/(1.-mid))
    power=np.where(y,rng.uniform(1.2,2.8,n),rng.uniform(.36,.78,n))
    depth=rng.uniform(.12,.35,(n,1))
    drift=rng.uniform(-.04,.04,(n,1))
    noise=np.cumsum(rng.normal(0,.007,(n,64)),axis=1)
    noise=(noise-noise[:,:1])-(noise[:,-1:]-noise[:,:1])*x
    close=100.*(1.+drift*x-depth*(1.-distance**power[:,None]))*np.exp(noise)
    opening=np.column_stack([close[:,0],close[:,:-1]])*np.exp(rng.normal(0,.005,close.shape))
    high=np.maximum(opening,close)*(1+rng.uniform(.001,.02,close.shape))
    low=np.minimum(opening,close)*(1-rng.uniform(.001,.02,close.shape))
    vol=rng.lognormal(12,.5,size=close.shape)
    return np.stack([opening,close,high,low,vol,np.ones_like(low)],axis=2),y


def prototype(img):
    x,y=simulated(8000,71732)
    test,yt=simulated(2000,51801)
    x=raster(x)
    test=raster(test)
    zero=lambda z:np.zeros((len(z),1),'f4')
    value=[]
    check=[]
    for r in (80309,52723):
        z=np.tile(y[:,None],(1,4)).astype('f4')
        net=learn_image('image',zero(x),x,z,r,epochs=8)
        check.append(scores(net,zero(test),test)[:,0])
        value.append(scores(net,zero(img),img)[:,0])
        emit('mxSynthetic',seed=r,train=len(x),test=len(yt),positive=yt.sum(),
             auc=auc(yt,check[-1]),digest=seal(net))
    return np.mean(value,axis=0)


def fitted(db,cups,cal):
    e=cups.e
    m,g=cups.mask,cups.geometry
    panel=Blocks(db)
    target=m['strict']
    assert np.all(target==(g['floor']>=.15))
    assert np.all(target^m['pointed'])
    # Four copies of the only task. No nuisance/non-target supervision.
    y=np.tile(target[:,None],(1,4)).astype('f4')
    active=np.ones(len(e),bool)
    def fit(k,x,typ='image',tab=None):
        return train(panel,e,active,y,x,k,x=tab,lag=208,years=BLOCKS,kinds=(typ,),
                     epochs=10,learner=learn_image if typ=='image' else None)
    x=np.column_stack([g[k] for k in ('depth','recovery','location','prior','relative',
                                      'right','width','handle','close')])
    raw={'context':fit('context',None,'linear',x)}
    for mode,key,size in [('full','daily',208),('weekly','partial',40)]:
        raw[mode]=fit(mode,pictures(db,cal,e.ix,key,size))
    img=raster(crop(db,cups))
    raw['crop']=fit('crop',img)
    raw['scramble']=fit('scramble',scramble(img))
    price=img.copy()
    price[:,32:]=0
    raw['price']=fit('price',price)
    volume=img.copy()
    volume[:,:32]=0
    raw['volume']=fit('volume',volume)
    raw['transfer']=prototype(img)
    # Evaluate discrimination on raw scores (no fitted reversal); use
    # only earlier scored blocks when setting thresholds.
    bank=forecasts(panel,e,active,y,raw,lag=0,years=BLOCKS)
    return bank


def effect(e,out,groups,span,period):
    a,b=span
    complete=(e.t>=a)&(e.t+10<=b)&out.mature
    x=np.zeros((b+1-a,len(groups),2,4))
    for j,flag in enumerate(groups.values()):
        for side,q in enumerate([~flag,flag]):
            u=complete&q
            np.add.at(x[:,j,side],e.t[u]-a,np.column_stack([np.ones(u.sum()),
                     out.fill[u],out.hit[u],np.nan_to_num(out.net[u])]))
    def gap(samples):
        first=samples[...,1,:]
        other=samples[...,0,:]
        def avg(w):
            return np.stack([w[...,3]/w[...,0],w[...,2]/w[...,1],w[...,3]/w[...,1]],axis=-1)
        return 100*(avg(first)-avg(other))
    actual=gap(x.sum(0))
    for d in (20,60):
        sims=circular_sum(x.reshape(len(x),-1),d,4000,81013+a+d).reshape(-1,len(groups),2,4)
        ok=(sims[:,:,:,1]>0).all((1,2))
        if ok.mean()<.9:continue
        joint,marginal=band(gap(sims[ok]),actual)
        for i,key in enumerate(groups):
            emit('mxContourDelta',period=period,mode=key,block=d,point=actual[i],
                 joint=joint[:,i],marginal=marginal[:,i])


def study(db):
    cal=calendar(db.dates)
    raw=scan(db,leadership(db).valid,cal)
    c=take(raw,raw.mask['strict']|raw.mask['pointed'])
    e=c.e
    f=fitted(db,c,cal)
    y=c.mask['strict']
    out=play(db,e,FIXED)
    free=play(db,e,TIME)
    for pr,(lo,hi) in TASKS.items():
        a,b=span=db.span(lo,hi)
        use=(e.t>=a)&(e.t<=b)
        table={k:v.raw[use] for k,v in f.items()}
        for rec in compare(e.t[use],y[use],table,span,'crop'):
            emit('mxContourPair',period=pr,control='crop',**rec)
        modes={'rule':y}
        for k,v in f.items():
            q=np.zeros(len(e),bool)
            for yr in BLOCKS:
                ix=(db.year[e.t]>=yr)&(db.year[e.t]<=BLOCKS[yr])
                prior=(db.year[e.t]>=2019)&(db.year[e.t]<yr)&np.isfinite(v.raw)
                if prior.any():q[ix]=v.raw[ix]>=np.median(v.raw[prior])
            scores0=v.raw[use]
            pred=q[use]
            emit('mxContour',period=pr,mode=k,calibrated=100*v.p[use].mean(),
                 accuracy=100*(pred==y[use]).mean(),**result(y[use],scores0,pred))
            modes[k]=q
        effect(e,out,modes,span,pr)
        for k,q in modes.items():
            for tag,x in [('upper',q),('lower',~q)]:
                emit('mxContourTrades',period=pr,mode=k,group=tag,
                     **stats(e,out,x,span,ci=k in ('rule','crop','transfer')),
                     free=stats(e,free,x,span,ci=False).get('ev'))
