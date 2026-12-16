"""Disentangle lost recency, denoising, lookback, and opportunity frequency."""
import numpy as np
from ..evaluate import emit
from ..pullback.walk import labels
from ..lead.counter import FIXED
from ..lead.explain import simple
from .bars import bars,calendar,paths,sequence
from .walk import SPANS,train,forecasts
from .measure import assessment,choices,offer_comparison,compare,simple_metrics
from .resolution import population,descendants


def repeated(x,count):
    """Repeat each week for its number of sessions, right-aligned as in inside."""
    n,m,c=x.shape
    if count.shape!=(n,m) or not ((count>0)&(count<=5)&(count==np.floor(count))).all():
        raise ValueError('session counts')
    y=np.zeros((n,5*m,c),dtype=x.dtype)
    for i in range(0,n,1024):
        r=slice(i,i+1024)
        length=count[r].astype(int)
        ij=np.repeat(np.arange(length.size),length.ravel())
        a,b=np.divmod(ij,m)
        j=np.arange(len(ij))-(length.sum(1).cumsum()[a]-m*5)
        y[r][a,j]=x[r][a,b]
    return y


def produce(db,e,out,y,cal):
    ids=e.ix
    seq,last=bars(db,cal,ids,40,'week')
    w=paths(seq,last)
    params=dict(kinds=('cnn',),seeds=(80309,52723,211997))
    raw={}
    def fit(k,x):
        raw[k]=train(db,e,out.fill,y,x,k,**params)
    fit('week',w)
    for label,k in [('day','daily'),('stale','stale'),('partial','partial'),('five','five'),('inside','inside')]:
        fit(label,sequence(db,cal,ids,k))
    fit('repeat',repeated(w,seq[:,:,5]))
    recent=np.zeros_like(w)
    recent[:,-8:]=paths(seq[:,-8:],seq[:,-9,1])
    fit('week8',recent)
    raw['blend']=(raw['day']+raw['week'])/2
    raw['liveblend']=(raw['day']+raw['partial'])/2
    return raw


def study(db):
    e,tab,seq,groups=population(db,'retest')
    out,y=labels(db,e,FIXED)
    cal=calendar(db.dates)
    raw=produce(db,e,out,y,cal)
    descendants(db,e,out,y,raw)
    # Fixed-target logistic control is based on ATR and distance from peak.
    from ..lead.explain import distance
    dist,goal=distance(db,e)
    raw['risk']=simple(db,e,out,FIXED,y[:,0],dist,goal)
    f=forecasts(db,e,out.fill,y,raw)
    assessment(db,e,out,f,groups=groups)
    choices(db,e,out,f,groups,extra=False)
    offer_comparison(db,e,out,{k:v.pick for k,v in f.items()},'day',group='all')
    for period,years in SPANS.items():
        span=db.span(*years)
        ix=out.fill&(e.t>=span[0])&(e.t+10<=span[1])
        for tag,ctrl,sub in [('age','stale',['week','week8','stale']),('history','inside',['inside','repeat'])]:
            for r in compare(e.t[ix],out.hit[ix],{k:f[k].p[ix] for k in sub},span,ctrl):
                emit('mxMatched',period=period,group=tag,control=ctrl,**r)
        for day in range(5):
            sel=ix&(cal.weekday[e.t]==day)
            if sel.sum()<20:continue
            for k in ('day','week','partial','five','stale','blend'):
                emit('mxWeekday',mode=k,weekday=day,period=period,**simple_metrics(out.hit[sel],f[k].p[sel]))
