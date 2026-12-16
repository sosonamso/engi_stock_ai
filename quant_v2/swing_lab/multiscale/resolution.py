"""Fixed daily decisions, alternate raw chart sequences, identical target."""
import numpy as np
from ..evaluate import emit
from ..pullback.walk import labels,annual
from ..pullback.events import find,features
from ..pullback.model import DEEP
from ..pullback.outcomes import PRIMARY
from ..lead.signals import leadership,inverse,retests
from ..lead.explain import additions
from ..lead.context import special
from ..lead.counter import FIXED
from .bars import calendar,bounds,sequence
from .walk import train,forecasts,SPANS,Score
from .measure import assessment,choices,offer_comparison,simple_metrics


def population(db,name):
    if name=='retest':
        tr=leadership(db)
        pat=retests(db,tr,inverse(db))
        x,seq=special(db,tr,pat)
        ctx,up=additions(db,pat)
        e=pat.e
        tab=np.column_stack([x,ctx])
        groups=dict(all=np.ones(len(e),bool),core=pat.masks['quiet']&up)
    elif name=='dip':
        e=find(db)
        tab,seq=features(db,e)
        groups=dict(all=np.ones(len(e),bool))
    else:raise ValueError('population')
    return e,tab,seq,groups


def audit(db,cal,e,out):
    for key in ['daily','week','partial','stale','five']:
        a,b=bounds(cal,e.t,40,key)
        assert np.all(b[:,-1]<=e.t)
        span=b[:,-1]-a[:,0]+1
        lag=e.t-b[:,-1]
        emit('mxSpan',mode=key,records=len(e),minWidth=span.min(),meanWidth=span.mean(),
             maxWidth=span.max(),minLag=lag.min(),maxLag=lag.max(),meanLag=lag.mean(),
             short=((b-a)<4).sum(),fridays=(cal.weekday[e.t]==4).sum(),matured=out.fill.sum())


def descendants(db,e,out,y,bank,tag='primary'):
    for key,tensor in bank.items():
        if tensor.ndim!=4:continue
        dim=tensor.shape[1:3]
        jobs={'init'+str(i+1):tensor[:,i:i+1] for i in range(dim[0])}
        if dim[1]==3:
            jobs.update({k:tensor[:,:,i:i+1] for i,k in enumerate(DEEP)})
        f=forecasts(db,e,out.fill,y,jobs)
        for p,years in SPANS.items():
            a,b=db.span(*years)
            use=(e.t>=a)&(e.t+10<=b)&out.fill
            for variant,v in f.items():
                sub=use&v.pick
                meta={} if sub.sum()<10 else dict(ev=100*out.net[sub].mean(),hit=100*out.hit[sub].mean())
                emit('mxSeed',family=tag,mode=key,variant=variant,period=p,taken=sub.sum(),**meta,
                     **simple_metrics(out.hit[use],v.p[use]))


def main(db,name):
    e,tab,base,groups=population(db,name)
    out,y=labels(db,e,FIXED)
    cal=calendar(db.dates)
    audit(db,cal,e,out)
    d=sequence(db,cal,e.ix,'daily')
    w=sequence(db,cal,e.ix,'week')
    raw={k:train(db,e,out.fill,y,seq,k) for k,seq in [('day',d),('week',w)]}
    raw['blend']=(raw['day']+raw['week'])/2
    raw['early']=train(db,e,out.fill,y,np.concatenate([d,w],axis=-1),'early')
    ref=annual(db,e,tab,base,y,out,FIXED,tag='fixed_'+name,years=range(2019,2027))
    raw['reference']=ref.raw['joint'][:,0]
    raw['addWeek']=(raw['reference']+raw['week'].mean((1,2))[:,0])*.5
    f=forecasts(db,e,out.fill,y,raw,trace=raw.keys())
    np.testing.assert_allclose(f['reference'].p,ref.prob['joint'][:,0],equal_nan=True)
    np.testing.assert_array_equal(f['reference'].pick,ref.raw['joint'][:,0]>=ref.limits[:,2])
    assessment(db,e,out,f,primary=('day','week','blend','early'),groups=groups,direct=True)
    choices(db,e,out,f,groups)
    for g,flag in groups.items():
        offer_comparison(db,e,out,{k:v.pick&flag for k,v in f.items()},'day',group=g)
    descendants(db,e,out,y,raw)
    if name=='dip':
        # The old task also required a recovery above the preceding high.
        other,target=labels(db,e,PRIMARY)
        for k,new in [('day',d),('week',w)]:
            raw[k]=train(db,e,other.fill,target,new,'peak_'+k)
        bank={k:raw[k] for k in ('day','week')}
        bank['blend']=(bank['day']+bank['week'])/2
        peak=forecasts(db,e,other.fill,target,bank)
        assessment(db,e,other,peak,family='peak',yearly=False)
        for k,v in peak.items():
            from .measure import stats
            for p,years in SPANS.items():
                emit('mxPeak',mode=k,period=p,**stats(e,other,v.pick,db.span(*years)))


def study(db):
    main(db,'retest')
