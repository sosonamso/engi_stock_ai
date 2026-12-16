"""Do weeks help outside all setup-conditioned samples? Last-Friday cross-sections."""
from datetime import date,timedelta
import numpy as np
from ..lead.signals import leadership,percentiles
from ..evaluate import emit
from ..pullback.events import Events
from ..pullback.metrics import auc
from ..rebuild.validation import circular_sum
from ..data import SEG,O,C,H,L,RAW,FEE
from .bars import calendar,bars,sequence
from .walk import train,SPANS
from .pixels import pictures,learn_image
from .dual import learn
from .recognize import Blocks,BLOCKS
from .measure import band
from .cupvalue import common

HORIZONS=(20,5,60)


def is_last(s):
    d=date.fromisoformat(s)
    return d.weekday()==4 and (d+timedelta(days=7)).month!=d.month


def frame(db,tr):
    decision=np.array([is_last(s) for s in db.dates])
    ids=np.flatnonzero(tr.valid & decision[db.t] & (db.year[db.t]>=2012))
    t,k=db.t[ids],db.sid[ids]
    p=db.tape[db.lut[t,k],C]
    return Events(ids,t,k,p,t,p,t)


def holding(db,e,horizon,through=.001):
    """Fixed opening cap. No survival conditioning beyond the scheduled buy."""
    t,k=e.t,e.sid
    mature=t+horizon<db.days
    fill=np.zeros(len(e),bool)
    net=np.zeros(len(e))
    hard=np.zeros(len(e))
    broken=np.zeros(len(e),bool)
    valid=np.flatnonzero(mature)
    for i in range(0,len(valid),4096):
        ids=valid[i:i+4096]
        j,s=t[ids],k[ids]
        before=db.tape[db.lut[j,s]]
        path=db.tape[db.lut[j[:,None]+np.arange(1,horizon+1),s[:,None]]]
        first=path[:,0]
        with np.errstate(invalid='ignore',divide='ignore'):
            filled=((first[:,SEG]==before[:,SEG])&(first[:,O]>0)&
                   (first[:,O]<=before[:,C]*1.05)&
                   (first[:,RAW]<=before[:,C]*1.05*before[:,RAW]/before[:,O])&
                   np.isclose(first[:,RAW]/first[:,O],before[:,RAW]/before[:,O],rtol=1.e-6,atol=0.))
        count=((path[:,:,SEG]==before[:,None,SEG]).cumprod(1)).sum(1)
        final=path[:,-1]
        lock=(final[:,H]==final[:,L])&(final[:,C]<path[:,-2,C]*
                       np.where(db.year[j+horizon]<=2015,.86,.72))
        missing=(count<horizon)|lock
        close=path[np.arange(len(ids)),np.maximum(count-1,0),C]
        unit=close/np.maximum(first[:,O],1.e-9)
        tax=db.tax[j+horizon]
        def after(slip,cut):
            v=unit*np.where(missing,1.-cut,1.)*(1-slip)*(1-FEE-tax)/((1+slip)*(1+FEE))-1.
            return np.where(filled,v,0.)
        fill[ids]=filled
        net[ids]=after(through,.30)
        hard[ids]=after(.002,1.)
        broken[ids]=filled&missing
    return fill,net,hard,broken


def prepare(db,e):
    paths={d:holding(db,e,d) for d in HORIZONS}
    eligible=paths[60][0]
    y=np.zeros((len(e),4),'f4')
    y[:,3]=paths[20][1]>0
    for t,left,count in zip(*np.unique(e.t,return_index=True,return_counts=True)):
        rows=np.arange(left,left+count)
        for i,d in enumerate(HORIZONS):
            mask,r=paths[d][:2]
            if t+d>=db.days:continue
            q=rows[mask[rows]]
            if not len(q):continue
            y[q,i]=r[q]>np.median(r[q])
            if t+60<db.days:np.testing.assert_array_equal(eligible[rows],mask[rows])
    return paths,eligible,y


def fit(db,cal,e,eligible,y):
    panel=Blocks(db)
    def net(k,z,kind='cnn',x=None,learner=None):
        return train(panel,e,eligible,y,z,k,x=x,lag=60,years=BLOCKS,kinds=(kind,),
                     learner=learner,sample=lambda tr,yr:common(tr,yr,30000)).mean((1,2))
    table={}
    x=db.z[e.ix]
    table['tab']=net('tab',None,'linear',x)
    d=sequence(db,cal,e.ix,'daily')
    w=sequence(db,cal,e.ix,'friday')
    table['day']=net('day',d)
    table['week']=net('week',w)
    table['blend']=.5*(table['day']+table['week'])
    table['twin']=net('twin',np.stack([d,w],1),'twin',learner=learn)
    del d,w
    for key,fr in [('dayImage','daily'),('weekImage','friday')]:
        table[key]=net(key,pictures(db,cal,e.ix,fr),'image',learner=learn_image)
    table['images']=.5*(table['dayImage']+table['weekImage'])
    table['joint']=.5*(table['images']+table['twin'])
    mom=db.tape[db.lut[e.t,e.sid],C]/db.tape[db.lut[e.t-63,e.sid],C]-1.
    for key,z in [('low',-db.x[e.ix,32]),('mom',mom)]:
        table[key]=np.repeat(z[:,None],4,axis=1)
    return table


def evaluate(tables,y,net,hard,fill,x):
    r=net[fill]
    a=percentiles(r)-.5
    if a.std()<1.e-12:raise ValueError('cross-section')
    result=[]
    market=100*net.mean()
    for scores in tables:
        assert np.isfinite(scores).all()
        order=np.lexsort((-x,-scores))
        q=scores[fill]
        p=percentiles(q)-.5
        rho=(a@p)/np.sqrt((a@a)*(p@p)) if (p@p)>1.e-12 else 0.
        ten=order[:10]
        dec=order[:max(1,len(order)//10)]
        result.append([rho,auc(y[fill],q),100*net[ten].mean(),100*net[dec].mean(),
                       100*hard[ten].mean(),100*fill[ten].mean(),
                       100*(net[ten]>0).mean(),100*net[ten].mean()-market,
                       100*net[dec].mean()-market,100*(hard[ten].mean()-hard.mean())])
    return np.array(result)


def summarise(db,e,tables,y,paths,period,span,h):
    a,b=span
    d=HORIZONS[h]
    ix=(e.t>=a)&(e.t+d<=b)
    fill,net,hard,broken=paths[d]
    values=[]
    ref=[]
    symbols=[]
    for t in np.unique(e.t[ix]):
        s=slice(*np.searchsorted(e.t,[t,t+1]))
        if fill[s].sum()<20:continue
        z=e.ix[s]
        results=evaluate([arr[s,h] for arr in tables.values()],y[s,h],net[s],hard[s],fill[s],db.x[z,44])
        ref.append([100*net[s].mean(),100*hard[s].mean(),100*fill[s].mean()])
        values.append(results)
        symbols.append(len(z))
    keys=list(tables)
    vals=np.stack(values)
    m=len(vals)
    mean=vals.mean(0)
    emit('mxMarket',period=period,horizon=d,dates=m,n=sum(symbols),fills=(fill&ix).sum(),
         broken=(broken&ix).sum(),baseline=np.mean(ref,0),sizes=np.percentile(symbols,[0,50,100]))
    for i,k in enumerate(keys):
        q=vals[:,i]
        emit('mxIC',period=period,mode=k,horizon=d,dates=m,ic=mean[i,0],auc=mean[i,1],
             ten=mean[i,2],decile=mean[i,3],hard=mean[i,4],fills=mean[i,5],wins=mean[i,6],
             premium=mean[i,7],wide=mean[i,8],costly=mean[i,9],positive=(q[:,0]>0).sum(),
             beat=(q[:,7]>0).sum(),median=np.median(q[:,7]),worst=q[:,7].min(),
             leave=np.sort(q[:,7])[:-1].mean())
    for block in (3,6):
        sim=circular_sum(vals.reshape(m,-1),block,4000,6377+a+block+h).reshape(-1,len(keys),mean.shape[1])/m
        for tag,j in [('ic',0),('ten',7),('decile',8)]:
            idx=keys.index('day')
            truth=mean[:,j]
            dif=truth-truth[idx]
            draws=sim[:,:,j]
            joint,single=band(draws-draws[:,idx:idx+1],dif)
            own,_=band(draws,truth)
            marg=np.percentile(draws,[2.5,97.5],axis=0)
            for i,k in enumerate(keys):
                emit('mxICBand',mode=k,period=period,block=block,horizon=d,metric=tag,value=truth[i],
                     interval=marg[:,i],family=own[:,i],diff=dif[i],joint=joint[:,i],marginal=single[:,i])


def study(db):
    cal=calendar(db.dates)
    e=frame(db,leadership(db))
    paths,eligible,y=prepare(db,e)
    tables=fit(db,cal,e,eligible,y)
    for p,yr in SPANS.items():
        for i in range(3):
            summarise(db,e,tables,y,paths,p,db.span(*yr),i)
