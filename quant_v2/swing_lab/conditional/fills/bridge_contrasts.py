"""Predeclared contrasts of annualized account growth and peak-to-trough risk."""
from itertools import permutations
import numpy as np
from .bridge_labels import BOOKS,CUBE,CASES,UNLIMITED
from .contest import paths

def name(s):return ''.join(v for v in 'VCNU' if v in s)or 'fixed'


def matrix():
    flags='VCN'
    vec=dict(zip(BOOKS,np.eye(len(BOOKS)),strict=True))
    desc=[]
    map_=[]
    def put(link,t,u,tag='-',coef=None):
        desc.append(dict(link=link,mode=t,control=u,factor=tag))
        map_.append(vec[t]-vec[u]if coef is None else coef)
    for t in BOOKS[1:]:put('ref',t,'B')
    for m in (*CUBE,*UNLIMITED):
        for w in 'VCNU':
            if w not in m:put('edge',name(m+w),m,w)
    for a,b in [('VN','F'),('VNU','FU')]:
        put('priority',b,a)
        put('event',name(a+'C'),b)
    for k,m in [('openNet','VCN'),('hw','VCNU')]:put('coverage',m,k)
    shap={}
    for base in ('fixed','U'):
        cur=name(base+flags)
        put('path',cur,base)
        delta={w:np.zeros(len(BOOKS))for w in flags}
        for seq in permutations(flags):
            left=base
            for w in seq:
                right=name(left+w)
                delta[w]+=(vec[right]-vec[left])/6.
                left=right
        assert np.allclose(sum(delta.values()),vec[cur]-vec[base])
        for w,v in delta.items():put('shapley',cur,base,w,v)
        shap[base]=delta
    for w in flags:
        put('interaction','VCNU','VCN',w,shap['U'][w]-shap['fixed'][w])
    assert len(desc)==len({tuple(v.values())for v in desc})==69
    a=np.array(map_)
    assert np.allclose(a.sum(axis=1),0)
    return desc,a


def resample(x,years,reps=4000,block=60):
    if years<=0 or reps<=1 or len(x)<block or block<=0 or not np.isfinite(x).all():raise ValueError('data')
    keys,v=matrix()
    if x.shape!=(len(x),v.shape[1]):raise ValueError('columns')
    n=len(x)
    rng=np.random.default_rng(20261216+block+n)
    start=rng.integers(0,n,(reps,(n+block-1)//block))
    series=[[],[]]
    for i in range(0,reps,32):
        ix=(start[i:i+32,:,None]+np.arange(block)).reshape(len(start[i:i+32]),-1)[:,:n]%n
        for base,r in zip(series,paths(x[ix],years)):
            base.append(r@v.T)
    for metric,point,chunks in zip(('cagr','draw'),paths(x[None,:,:],years),series):
        y=v@point[0]
        dist=np.concatenate(chunks)
        sd=dist.std(0,ddof=1)
        peak=np.max(np.abs(dist-y)/np.where(sd>1.e-9,sd,np.inf),axis=1)
        margin=np.quantile(peak,.95)*sd
        for j,meta in enumerate(keys):
            yield dict(metric=metric,**meta,block=block,reps=reps,pairs=len(keys),diff=y[j],
                       interval=np.percentile(dist[:,j],[2.5,97.5]),
                       simultaneous=[y[j]-margin[j],y[j]+margin[j]])
