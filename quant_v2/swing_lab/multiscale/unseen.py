"""Blocked recognition with both the security and full price window held out."""
import numpy as np
from ..evaluate import emit
from ..lead.signals import leadership,dedup
from ..pullback.model import platt,calibrate
from ..pullback.metrics import auc
from .walk import train
from .recognize import result,average_precision,Blocks,BLOCKS,TASKS,balanced
from .pixels import pictures,scramble,learn_image
from .cup import scan
from .bars import calendar
from .measure import band


def splitfit(db,e,labels,image,key,folds=3,lag=208,epochs=6):
    """Train two thirds through the cutoff. Hold out the last third by issuer.
    Before each prediction, past score normalization excludes that same third.
    """
    y=labels[:,0].astype(bool)
    pred=np.full(len(e),np.nan)
    original=pred.copy()
    above=np.zeros(len(e),bool)
    seen=np.zeros(len(e),int)
    for j in range(folds):
        withheld=e.sid%folds==j
        def sampler(tr,yr):
            chosen=balanced(tr,yr,y)
            assert not withheld[chosen].any()
            return chosen
        raw=train(Blocks(db),e,~withheld,labels,image,key+str(j),
                  years=BLOCKS,kinds=('image',),lag=lag,learner=learn_image,
                  epochs=epochs,sample=sampler).mean((1,2))[:,0]
        # For cutoff construction, only earlier forecasts on OTHER issuers.
        for yr in BLOCKS:
            a,b=db.span(yr,BLOCKS[yr])
            history=(e.t+lag<a)&np.isfinite(raw)&~withheld
            now=withheld&(e.t>=a)&(e.t<=b)
            if not now.any():continue
            assert not set(e.sid[now])&set(e.sid[history])
            assert not history.any() or e.t[history].max()+lag<a
            if yr>=2021:assert history.sum()>50
            threshold=np.quantile(raw[history],.9) if history.any() else np.inf
            original[now]=raw[now]
            pred[now]=calibrate(raw[now],platt(raw[history],y[history]))
            above[now]=raw[now]>=threshold
            seen[now]+=1
            emit('mxUnseenFold',mode=key,fold=j,year=yr,held=len(np.unique(e.sid[now])),
                 count=now.sum(),prior=history.sum(),q=threshold)
    active=db.year[e.t]>=2019
    assert np.isfinite(pred[active]).all() and np.all(seen==active)
    return pred,above,original


def weighted(labels,scores,groups,weights):
    """Vectorized, tie-aware AP and AUC with group counts as sample weights."""
    order=np.argsort(-scores,kind='stable')
    start=np.flatnonzero(np.r_[True,np.diff(scores[order])!=0])
    w=weights[:,groups[order]]
    pos=np.add.reduceat(w*labels[order],start,axis=1)
    total=np.add.reduceat(w,start,axis=1)
    neg=total-pos
    a=pos.sum(1)
    b=neg.sum(1)
    cumulative=total.cumsum(1)
    prec=pos.cumsum(1)/np.maximum(cumulative,1.)
    with np.errstate(invalid='ignore',divide='ignore'):
        pr=100*(prec*pos).sum(1)/a
        area=(pos*(b[:,None]-neg.cumsum(1)+.5*neg)).sum(1)/(a*b)
    return np.column_stack([pr,area])


def curves(t,sid,y,table,span,period,group,reps=3000):
    a,b=span
    count=b-a+1
    g,n=np.unique(sid,return_inverse=True)
    tags=list(table)
    point=np.array([[100*average_precision(y,v),auc(y,v)] for v in table.values()])
    for sample in ('issuer','date60'):
        rng=np.random.default_rng(31851+a)
        res=[]
        for i in range(0,reps,48):
            size=min(reps-i,48)
            if sample=='issuer':
                selected=rng.integers(0,len(g),(size,len(g)))
                weights=np.zeros((size,len(g)))
                groups=n
            else:
                roots=rng.integers(0,count,(size,(count+59)//60))
                selected=(roots[:,:,None]+np.arange(60)).reshape(size,-1)[:,:count]%count
                weights=np.zeros((size,count))
                groups=t-a
            np.add.at(weights,(np.arange(size)[:,None],selected),1.)
            res.append(np.stack([weighted(y,v,groups,weights) for v in table.values()],axis=1))
        samples=np.vstack(res)
        samples=samples[np.isfinite(samples).all((1,2))]
        if len(samples)<.9*reps:continue
        gap=point-point[:1]
        joint,single=band(samples-samples[:,:1],gap)
        interval=np.percentile(samples,[2.5,97.5],axis=0)
        for i,tag in enumerate(tags):
            emit('mxCurves',mode=tag,group=group,period=period,method=sample,n=len(y),reps=len(samples),
                 control=tags[0],diff=gap[i],point=point[i],interval=interval[:,i],
                 joint=joint[:,i],marginal=single[:,i])


def study(db):
    cal=calendar(db.dates)
    c=scan(db,leadership(db).valid,cal,fridays=True)
    e,m=c.e,c.mask
    img=pictures(db,cal,e.ix,'friday')
    labels=np.column_stack([m[k] for k in ('strict','round','loose','dry')]).astype('f4')
    table={}
    for k in ('weekly','scramble','price','volume'):
        x=scramble(img) if k=='scramble' else img.copy()
        if k=='price':x[:,32:]=0
        if k=='volume':x[:,:32]=0
        table[k]=splitfit(db,e,labels,x,k)
    separate=np.zeros(len(e),bool)
    separate[dedup(e.sid,e.t)]=True
    for p,years in TASKS.items():
        a,b=span=db.span(*years)
        active=(e.t>=a)&(e.t<=b)
        for g,ix in [('all',active),('distinct',active&separate),
                     ('pointed',active&(m['strict']|m['pointed']))]:
            y=m['strict'][ix]
            for k,(value,sel,raw) in table.items():
                emit('mxHeld',period=p,group=g,mode=k,**result(y,value[ix],sel[ix]),
                     raw=auc(y,raw[ix]),symbols=len(np.unique(e.sid[ix])),dates=len(np.unique(e.t[ix])))
            if p=='test' or g=='all':
                curves(e.t[ix],e.sid[ix],y,{k:v[0][ix] for k,v in table.items()},span,p,g)
