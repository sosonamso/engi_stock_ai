"""A signal defined on calendar weeks, not merely a weekly predictor of a daily setup."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..lead.signals import leadership
from ..pullback.events import Events
from ..pullback.walk import labels

from .bars import calendar,bounds,bars,sequence
from .cup import sector_up
from .walk import SPANS,train,forecasts,FIXED
from .measure import assessment,choices,offer_comparison,stats
from .resolution import descendants
from .pixels import pictures,learn_image


def test_week(x):
    c,v,n=x[:,:,1],x[:,:,4],x[:,:,5]
    if c.shape[1]!=40:raise ValueError('40 completed sessions of weekly data')
    i=np.arange(len(c))
    peak=39-np.argmax(c[:,-1:-6:-1],axis=1)
    price=c[i,peak]
    prev=peak[:,None]+np.arange(-13,0)
    high=c[i[:,None],prev].max(1)
    low=c[i[:,None],prev].min(1)
    pos=np.arange(40)[None,:]
    after=pos>peak[:,None]
    dip=np.min(np.where(after,c,np.inf),axis=1)
    ok=((peak<39)&(price>high)&(price>=1.2*low)&(c[:,-1]<=price*.96)&(dip>=price*.88))
    def avg(a):
        return (v*n*a).sum(1)/np.maximum((n*a).sum(1),1.)
    vol=avg(after)/avg((pos>=peak[:,None]-9)&(pos<=peak[:,None]))
    ma10,ma30=c[:,-10:].mean(1),c[:,-30:].mean(1)
    trend=(c[:,-1]>ma10)&(ma10>ma30)&(ma30>c[:,-34:-4].mean(1))
    return ok,peak,price,low,vol,trend


def cohort(db,cal,valid):
    q=np.flatnonzero(valid&(cal.weekday[db.t]==4)&(db.t>=225))
    sets=[]
    for i in range(0,len(q),4096):
        ids=q[i:i+4096]
        x,_=bars(db,cal,ids,40,'friday')
        ok,peak,price,low,vol,trend=test_week(x)
        day=bounds(cal,db.t[ids],40,'friday')[1][np.arange(len(ids)),peak]
        sets.append(tuple(z[ok] for z in (ids,day,price,low,vol,trend)))
    ix,day,price,low,vol,trend=map(np.concatenate,zip(*sets))
    t=db.t[ix]
    sid=db.sid[ix]
    recent={}
    seen={}
    keep=[]
    for j,(d,k,g) in enumerate(zip(t,sid,day)):
        if g<=seen.get(k,-1):continue
        seen[k]=g
        if d>recent.get(k,-10000)+10:
            recent[k]=d
            keep.append(j)
    q=np.asarray(keep,int)
    e=Events(ix,t,sid,price,day,low,t)
    return e.subset(q),vol[q],trend[q]


def study(db):
    cal=calendar(db.dates)
    tr=leadership(db)
    e,v,trend=cohort(db,cal,tr.valid)
    up=sector_up(db)[e.ix]
    dry=v<=.8
    assert (cal.weekday[e.t]==4).all() and (e.t>e.day).all()
    sets=dict(all=np.ones(len(e),bool),dry=dry,trend=trend,quiet=dry&trend,core=up&dry&trend)
    emit('mxFriday',count=len(e),first=int(db.dates[e.t[0]]),dates=len(np.unique(e.t)),
         symbols=len(np.unique(e.sid)),fridays=(cal.weekday==4).sum(),
         tradingWeeks=len(cal.first),after2019=(db.year[e.t]>=2020).sum())
    daily=sequence(db,cal,e.ix,'daily')
    week=sequence(db,cal,e.ix,'friday')
    for task,rule in [('swing',FIXED),('longer',replace(FIXED,days=20,gain=.12,stop=.05))]:
        out,y=labels(db,e,rule)
        def fit(key,x,**kw):
            return train(db,e,out.fill,y,x,task+'_'+key,lag=rule.maturity,**kw)
        raw=dict(day=fit('day',daily),week=fit('week',week))
        raw['blend']=(raw['day']+raw['week'])/2
        if task=='swing':
            for k,frame in [('dayImage','daily'),('weekImage','friday')]:
                raw[k]=fit(k,pictures(db,cal,e.ix,frame),kinds=('image',),learner=learn_image)
            raw['images']=(raw['dayImage']+raw['weekImage'])/2
            descendants(db,e,out,y,raw,'friday')
        f=forecasts(db,e,out.fill,y,raw,lag=rule.maturity)
        groups=dict(all=sets['all'],quiet=sets['quiet'])
        assessment(db,e,out,f,primary=('day','week','blend'),groups=groups,lag=rule.days,
                   family=task,direct=True)
        offer_comparison(db,e,out,{k:v.pick for k,v in f.items()},'day',lag=rule.maturity,
                         family=task,group='all')
        if task=='swing':
            choices(db,e,out,f,groups)
        for pr,years in SPANS.items():
            for key,sel in {**sets,**{k:z.pick for k,z in f.items()}}.items():
                emit('mxFridays',family=task,mode=key,period=pr,
                     **stats(e,out,sel,db.span(*years),rule.days,ci=True))
