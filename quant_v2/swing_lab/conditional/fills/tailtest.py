"""Out-of-year loss forecasts. Liquidation and absolute loss are distinct."""
from dataclasses import replace
import numpy as np
from ...diagnostics import auc
from ...calibration import forecast
from ...evaluate import emit
from ..statistics import weights
from .hold_learning import split,train,AGE

ORIGINAL='relative'
CAPITAL='absolute'
MODULES=('blend','structure','price','full')


def amounts(paths,s):
    gross=np.full(len(s.y),np.nan)
    for j,i in enumerate(s.indices):
        if not np.isfinite(s.y[j]):continue
        r=paths.traces[i]
        close=next(e for e in r.days if e.age==AGE)
        u,v=paths.effect(i,close,paths.db.days-1)
        gross[j]=u.pnl
        assert abs(gross[j]-v.pnl-s.y[j])<1.e-9
    assert np.array_equal(np.isfinite(gross),np.isfinite(s.y))
    return gross


def fit(db,s,amount,epochs=8):
    answer={}
    use=dict(structure=s.x['price'][:,:4],price=s.x['price'],full=s.x['full'])
    for key,y in ((ORIGINAL,s.y),(CAPITAL,amount)):
        q=replace(s,y=y)
        val,_,risk=train(db,q,'B' if key==ORIGINAL else 'Babs',epochs=epochs)
        item=dict(mlp=risk['mlp'],cnn=risk['cnn'],lstm=risk['lstm'],gru=risk['gru'],
                  blend=risk['blend'],base=risk['constant'])
        for k,x in use.items():
            v=np.full(len(y),np.nan)
            for year in range(2022,2027):
                a,b=split(q,*db.span(year,year))
                v[b]=forecast(x[a],(y[a]<=-.08).astype(float),x[b],True)
            assert np.array_equal(np.isfinite(v),np.isfinite(risk['blend']))
            item[k]=v
        answer[key]=item
        if key==ORIGINAL:ev=val['blend']
    return answer,ev


def by_day(y,z,t):
    loc=np.flatnonzero(np.r_[True,t[1:]!=t[:-1],True])
    pooled=0.
    total=0
    vals=[]
    for i,j in zip(loc[:-1],loc[1:]):
        win=y[i:j]
        n=win.sum()*(len(win)-win.sum())
        if n==0:continue
        v=auc(win,z[i:j])
        pooled+=v*n
        total+=n
        vals.append(v)
    out=dict(dates=len(vals),pairs=total)
    if len(vals)>=10:out.update(equal=np.mean(vals),pooled=pooled/total)
    return out


def rank_parts(y,z):
    """Sorted indices; prefix positions for ties in each positive case."""
    o=np.argsort(z,kind='stable')
    rank=z[o]
    yes=y[o].astype(bool)
    low=np.searchsorted(rank,rank[yes],side='left')
    high=np.searchsorted(rank,rank[yes],side='right')
    return o,yes,low,high


def weighted_auc(shape,weight):
    o,yes,low,high=shape
    mass=weight[:,o]
    positive=mass[:,yes]
    mass[:,yes]=0
    prefix=np.column_stack((np.zeros(len(mass)),np.cumsum(mass,axis=1)))
    numerator=(positive*(prefix[:,low]+prefix[:,high])).sum(1)
    denom=2*prefix[:,-1]*positive.sum(1)
    return np.divide(numerator,denom,out=np.full(len(mass),np.nan),where=denom>0)


def compare(y,forecasts,t,span,block,reps=4000):
    start,end=span
    assert start<=t.min()<=t.max()<=end
    w=weights(end-start+1,block,reps)
    out=[]
    point=[]
    for code in MODULES:
        pred=forecasts[code]
        plan=rank_parts(y,pred)
        estimate=auc(y,pred)
        assert abs(weighted_auc(plan,np.ones((1,len(y))))[0]-estimate)<1.e-9
        point.append(estimate)
        a=np.concatenate([weighted_auc(plan,w[j:j+80,t-start]) for j in range(0,reps,80)])
        out.append(a)
    matrix=np.column_stack(out)
    r=matrix[np.isfinite(matrix).all(1)]
    if len(r)<.95*reps:return []
    delta=r[:,0:1]-r[:,1:]
    value=point[0]-np.asarray(point[1:])
    sd=delta.std(0,ddof=1)
    draw=np.max(np.abs(delta-value)/np.where(sd>1.e-9,sd,np.inf),1)
    margin=np.quantile(draw,.95)*sd
    result=[]
    for k,other in enumerate(MODULES[1:]):
        result.append(dict(block=block,n=len(y),reps=len(r),mode='blend',control=other,
                 diff=value[k],interval=np.percentile(delta[:,k],[2.5,97.5]),
                 simultaneous=[value[k]-margin[k],value[k]+margin[k]],
                 level=np.percentile(r[:,0],[2.5,97.5]),controlLevel=np.percentile(r[:,k+1],[2.5,97.5])))
    return result


def report_area(y,prob,t,sel):
    v=y[sel];p=prob[sel];u=t[sel]
    out=dict(n=len(v),events=v.sum(),dates=len(np.unique(u)))
    if min(len(v)-v.sum(),v.sum())<10:return out
    assert np.isfinite(p).all() and np.all(u[1:]>=u[:-1])
    out.update(rate=100*v.mean(),auc=auc(v,p),matched=by_day(v,p,u))
    return out


def summary(y,p):
    assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    out=dict(n=len(y),events=y.sum())
    if len(y)>=10:
        v=np.clip(p,1.e-7,1-1.e-7)
        out.update(pred=100*p.mean(),actual=100*y.mean(),brier=np.mean((p-y)**2),
                   logloss=-np.mean(y*np.log(v)+(1-y)*np.log(1-v)))
    return out


def evaluate(s,prediction,amount,span,ids,meta):
    first,last=span
    keep=(s.origin>=first)&(s.ready<=last)&np.isfinite(s.y)
    if ids is not None:keep&=np.isin(s.indices,list(ids))
    ix=np.flatnonzero(keep)
    paid=s.x['price'][ix,0]
    dist=s.x['price'][ix,1]
    atr=s.x['price'][ix,2]
    score=s.y[ix]
    net=amount[ix]
    t=s.decision[ix]
    assert np.all(t[:-1]<=t[1:])
    close=np.ones(len(ix),bool)
    rel=score<=-.08
    absbad=net<=-.08
    emit('rsTailOverlap',**meta,n=len(ix),relative=rel.sum(),absolute=absbad.sum(),
         both=(rel&absbad).sum(),gain=(rel&(net>0)).sum(),stressed=(absbad&(score>0)).sum())
    for k,y,b,opposite in ((ORIGINAL,rel,.15,CAPITAL),(CAPITAL,absbad,.30,ORIGINAL)):
        q={a:v[ix] for a,v in prediction[k].items()}
        q.update(other=prediction[opposite]['blend'][ix])
        orient=1 if k==ORIGINAL else -1
        label=dict(target=k,**meta)
        for name,v in {**q,**dict(paid=orient*paid,distance=orient*dist,atr=atr)}.items():
            valid=report_area(y,v,t,close)
            if name in q:valid.update(summary(y,v))
            emit('rsTailScore',**label,mode=name,**valid)
            if meta['period']!='main' or name not in MODULES:continue
            for key,part in [('down',paid<0),('up',paid>=0)]:
                emit('rsTailPart',**label,mode=name,part=key,**report_area(y,v,t,part))
            groups={'alert':v>=b,'quiet':v<b,'lt5':v<.05,'5to10':(v>=.05)&(v<.1),
                    '10to15':(v>=.1)&(v<.15),'15to20':(v>=.15)&(v<.20),
                    '20to30':(v>=.2)&(v<.30),'ge30':v>=.30}
            for tier,m in groups.items():
                stats=summary(y[m],v[m])
                if m.sum()>=10:
                    stats.update(continuation=100*score[m].mean(),exit=100*(net[m]-score[m]).mean(),
                        realized=100*net[m].mean(),price=100*paid[m].mean(),distance=100*dist[m].mean(),
                        tail=np.quantile(score[m]*100,.05),helped=100*(score[m]<0).mean())
                emit('rsTailBand',**label,mode=name,part=tier,**stats)
        if meta['period']=='main' and min(y.sum(),len(y)-y.sum())>=10:
            for block in (20,60):
                for fields in compare(y,q,t,span,block):
                    emit('rsTailCI',**label,**fields)
