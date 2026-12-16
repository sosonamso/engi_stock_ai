"""Factorial label contrasts, with a common resample index for all books."""
from itertools import permutations
import numpy as np
from .contest import paths

FLAGS='LHW'
TRANSFORMS=('raw','L','H','LH','W','LW','HW','LHW')
MODELS=('B',)+TRANSFORMS


def utility(x,key):
    if key not in TRANSFORMS:raise ValueError('transform')
    y=np.asarray(x,float)
    if 'L' in key:y=np.maximum(y,-.07)
    if 'H' in key:y=np.minimum(y,.15)
    if 'W' in key:y=y+.5*np.minimum(y,0.)
    return y


def name(s):
    return ''.join(k for k in FLAGS if k in s) or 'raw'


def matrix():
    index=np.eye(len(MODELS))
    vec=dict(zip(MODELS,index))
    desc=[]
    weights=[]
    def put(kind,factor,mode,control,x):
        desc.append(dict(contrast=kind,factor=factor,mode=mode,control=control))
        weights.append(x)

    for v in TRANSFORMS:put('benchmark','-',v,'B',vec[v]-vec['B'])
    for flag in FLAGS:
        for control in TRANSFORMS:
            if flag in control:continue
            mode=name(control+flag)
            put('edge',flag,mode,control,vec[mode]-vec[control])
    accum={k:np.zeros(len(MODELS))for k in FLAGS}
    for perm in permutations(FLAGS):
        prev='raw'
        for k in perm:
            cur=name(prev+k)
            accum[k]+=(vec[cur]-vec[prev])/6.
            prev=cur
        assert prev=='LHW'
    for f,v in accum.items():
        put('shapley',f,'LHW','raw',v)
    put('total','-','LHW','raw',vec['LHW']-vec['raw'])
    a=np.array(weights)
    assert a.shape==(24,9) and np.allclose(a.sum(axis=1),0.)
    assert np.allclose(a[-4:-1].sum(axis=0),a[-1])
    return desc,a


def resample(x,years,block=60,reps=4000):
    meta,proj=matrix()
    n=len(x)
    if x.shape!=(n,len(MODELS)) or years<=0 or n<block or block<1 or reps<2:
        raise ValueError('dimensions')
    if not np.isfinite(x).all():raise ValueError('non-finite input')
    rng=np.random.default_rng(20261216+block+n)
    first=rng.integers(0,n,(reps,(n+block-1)//block))
    trial=[[],[]]
    for i in range(0,reps,32):
        idx=(first[i:i+32,:,None]+np.arange(block)).reshape(len(first[i:i+32]),-1)[:,:n]%n
        for c,v in zip(trial,paths(x[idx],years)):
            c.append(v@proj.T)
    for metric,v,arr in zip(('cagr','draw'),paths(x[None,:,:],years),trial):
        point=proj@v[0]
        dist=np.concatenate(arr)
        sd=dist.std(axis=0,ddof=1)
        maxdev=(np.abs(dist-point)/np.where(sd>1.e-9,sd,np.inf)).max(1)
        width=np.quantile(maxdev,.95)*sd
        assert np.allclose(dist[:,-1],dist[:,-4:-1].sum(axis=1))
        for j,t in enumerate(meta):
            yield dict(**t,metric=metric,diff=point[j],block=block,reps=reps,pairs=len(meta),
                interval=np.percentile(dist[:,j],[2.5,97.5]),
                simultaneous=[point[j]-width[j],point[j]+width[j]])
