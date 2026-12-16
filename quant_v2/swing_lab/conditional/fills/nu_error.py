"""Paired calendar draws shared across wallet and execution variants."""
from dataclasses import dataclass
import numpy as np

from ...rebuild.validation import circular_sum


@dataclass
class Family:
    # Values are daily contributions with time in rows and models in columns.
    values:np.ndarray
    attrs:dict
    names:tuple
    years:float=0.
    dates:object=None

    def check(self):
        n,k=self.values.shape
        if n<1 or k!=len(self.names)or k<2 or len(set(self.names))!=k:raise ValueError('models')
        if not np.isfinite(self.values).all():raise ValueError('observations')
        if self.dates is not None:
            q=np.asarray(self.dates)
            if self.years or q.shape!=(n,) or not np.isin(q,[0,1]).all() or not q.any():raise ValueError('dates')
            if self.values[~q.astype(bool)].any():raise ValueError('unmatched')
        elif self.years<=0:raise ValueError('years')

    def sample(self,block,reps,seed):
        self.check()
        a=self.values
        if self.dates is not None:a=np.column_stack([a,self.dates])
        s=np.vstack([a.sum(0),circular_sum(a,block,reps,seed)])
        if self.dates is None:
            values=100*np.expm1(s/self.years)
        else:
            if np.any(s[:,-1]<=0):raise ValueError('empty resample')
            values=s[:,:-1]/s[:,[-1]]
        return values[:,1:]-values[:,[0]]


def adjusted(groups,block=60,reps=4000):
    """Two-sided simultaneous intervals for differences from the first arm."""
    if not groups or len({len(g.values)for g in groups})!=1:raise ValueError('clock')
    if not 1<=block<=len(groups[0].values)or reps<3:raise ValueError('sampling')
    seed=9071+block+len(groups[0].values)
    data=np.column_stack([g.sample(block,reps,seed)for g in groups])
    info=[dict(**g.attrs,control=g.names[0],mode=k)for g in groups for k in g.names[1:]]
    if len(info)!=data.shape[1] or not np.isfinite(data).all():raise ValueError('simulation')
    point=data[0]
    sigma=np.std(data[1:],axis=0,ddof=1)
    dev=np.abs(data[1:]-point)/np.where(sigma>1.e-10,sigma,np.inf)
    extreme=dev.max(1)
    quantile=np.quantile(extreme,.95)
    local=np.percentile(data[1:],[2.5,97.5],axis=0).T
    for i,tag in enumerate(info):
        radius=quantile*sigma[i]
        lo=point[i]-radius
        hi=point[i]+radius
        yield dict(**tag,block=block,reps=reps,pairs=len(info),days=len(groups[0].values),
            diff=point[i],sd=sigma[i],cut=quantile,interval=local[i],simultaneous=[lo,hi])


def datesum(values,keys):
    """Contribution without reallocating removed names to other positions."""
    keys=np.asarray(keys)
    x=np.asarray(values)
    if keys.shape!=x.shape or x.ndim!=1 or not np.isfinite(x).all():raise ValueError('entries')
    _,codes=np.unique(keys,return_inverse=True)
    y=np.sort(np.bincount(codes,weights=x))
    if len(y)<10:raise ValueError('coverage')
    def exclude(v,n):return (v[:-n].sum(),v[n:].sum())
    return dict(units=len(y),pos=(y>1.e-10).sum(),neg=(y<-1.e-10).sum(),total=y.sum(),
        without1=exclude(y,1),without5=exclude(y,5),without10=exclude(y,10),
        top=y[-1],bottom=y[0])
