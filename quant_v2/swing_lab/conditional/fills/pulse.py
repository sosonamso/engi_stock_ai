"""Do stronger dates or better names explain target touches?

Activation counts in the attribution use future observations, and are
never used in the orders. The separate forecast uses T and earlier only.
"""
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ...shortlist import prepare
from ...rebuild.validation import circular_sum
from ..ledger import compare
from ..statistics import period
from ..opportunity import labels
from ..router import ridge
from .execution import plan,rise,source,recovery_arms
from .friction import PERIODS


def terms(base,wait,hit):
    """Each row = 10 T-close names. All returns include zeros for misses.
    Last three terms are descriptive counterfactuals, not trading signals."""
    if base.shape!=wait.shape or base.shape!=hit.shape or base.shape[1]!=10:raise ValueError('shape')
    if np.any((wait!=0)&~hit):raise ValueError('inconsistency')
    x=hit.astype(float)
    rate=x.mean(1)
    open_day=base.mean(1)
    new=wait.mean(1)
    picked=(base*x).mean(1)
    return np.column_stack((np.ones(len(x)),rate,open_day,new,picked,rate*open_day))


FIELDS='rate open stop management identity timing cash delta'.split()


def effects(total):
    scaled=np.asarray(total).T
    n=scaled[0]
    r,b,v,p,q=scaled[1:]/n
    diff=np.array([r,b,v,v-p,p-q,q-r*b,(r-1)*b,v-b])*100
    np.testing.assert_allclose(diff[3:7].sum(axis=0),diff[7],atol=1.e-10)
    return diff


def attribute(db,a):
    b=labels(db,a.opening,a.ix)
    v=labels(db,source(a,rise(a)),a.ix)
    for p in PERIODS:
        first,last=period(db,p)
        active=(b.t>=first)&(b.t+HOLD<=last)
        days=b.t[active].reshape(-1,10)
        assert (days==days[:,:1]).all()
        t=days[:,0]
        r,s,x=[val[active].reshape(-1,10) for val in (b.gain,v.gain,v.fill)]
        table=np.zeros((last-first+1,6))
        table[t-first]=terms(r,s,x)
        stats=dict(zip(FIELDS,effects(table.sum(axis=0))))
        for length in (20,60):
            sample=circular_sum(table,length,4000,16016+length)
            valid=sample[:,0]>0
            z=effects(sample[valid])
            stats['ci'+str(length)]=dict(zip(FIELDS,np.percentile(z,[2.5,97.5],axis=1).T))
        for k,idx in [('top3',np.arange(3)),('middle',np.arange(3,7)),('last',np.arange(7,10))]:
            a1,v1,h1=r[:,idx],s[:,idx],x[:,idx]
            stats[k]=dict(open=100*a1.mean(),delayed=100*v1.mean(),
                          delta=100*(v1-a1).mean(),rate=100*h1.mean())
        emit('rsIdentity',period=p,dates=len(t),**stats)
        count=x.sum(1)
        for i,j in ((0,2),(3,4),(5,5),(6,7),(8,10)):
            keep=(count>=i)&(count<=j)
            if keep.sum()<10:continue
            emit('rsFutureCount',period=p,lower=i,upper=j,n=keep.sum(),
                 rate=100*x[keep].mean(),open=100*r[keep].mean(),delayed=100*s[keep].mean(),
                 delta=100*(s[keep]-r[keep]).mean(),advance=100*(r[keep].mean(1)>0).mean())


def past(x,width):
    z=np.r_[0.,np.cumsum(x)]
    day=np.arange(len(x))
    left=np.maximum(0,day-width)
    return np.where(day>0,(z[day]-z[left])/np.maximum(1,day-left),.50)


def forecasts(db,a,top):
    t=a.base.t.reshape(-1,10)[:,0]
    # Target from T+1. At T close the PREVIOUS B signal's count is known.
    y=rise(a).fill.reshape(-1,10).mean(1)
    dates=db.year[t]
    ix=a.ix.reshape(-1,10)
    f={w:past(y,w) for w in (1,5,20,63)}
    market=db.breadth
    proxy=db.x[ix][:,:,[0,1,2,20,32,39,40,44]]
    z=np.column_stack((market[t],market[t]-market[t-5],market[t]-market[t-20],
                       f[1],f[5],f[20],f[63],proxy.mean(1),proxy.std(1),db.base[ix].mean(1)))
    assert np.isfinite(z).all() and (t[1:]>t[:-1]).all()
    pred={k:np.full_like(y,.5) for k in ('ridge','baseline')}
    for year in range(2020,2027):
        cut=np.searchsorted(db.dates,str(year)+'0101')
        tr=t+1<cut
        use=dates==year
        assert tr.sum()>=200 and t[tr].max()+1<t[use].min()
        pred['ridge'][use]=np.clip(ridge(z[tr],y[tr],z[use]),0.,1.)
        pred['baseline'][use]=y[tr].mean()
        emit('rsPulseFold',year=year,trained=tr.sum(),test=use.sum(),known=db.dates[t[tr].max()+1],
             target=db.dates[t[use].min()])
    pred.update(lag=f[1],five=f[5],wide=f[63])
    for p in ('prior','test','since',('20260101','20261214')):
        first,last=period(db,p)
        valid=(t>=first)&(t+1<=last)
        obs=y[valid]
        null=np.mean((obs-pred['baseline'][valid])**2)
        for k,v in pred.items():
            est=v[valid]
            high=est>=.5
            rec=dict(period=p,mode=k,n=len(obs),observed=10*obs.mean(),expected=10*est.mean(),
                     improvement=100*(1.-np.mean((obs-est)**2)/null),
                     mae=10*np.mean(abs(obs-est)),rmse=10*np.sqrt(np.mean((obs-est)**2)),
                     high=high.sum(),direction=100*((obs>=.5)==high).mean())
            if np.std(est)>1.e-9:rec.update(corr=np.corrcoef(obs,est)[0,1])
            if min(high.sum(),len(high)-high.sum())>=10:
                rec.update(above=10*obs[high].mean(),below=10*obs[~high].mean())
            emit('rsPulse',**rec)
    return t,pred


def select(s,t,rate,kind):
    prior=np.zeros(len(s.queue),int)
    prior[t]=np.where(rate>=.50,10,0) if kind=='gate' else np.rint(10*rate).astype(int)
    if np.any((prior<0)|(prior>10)):raise ValueError('count')
    return replace(s,queue=[row[:prior[i]] for i,row in enumerate(s.queue)])


def study(db):
    top=prepare(db)
    a=plan(db,top,'regular')
    attribute(db,a)
    t,pred=forecasts(db,a,top)
    for tag,rsi in recovery_arms(db).items():
        if tag!='regular':a=plan(db,top,tag)
        arm=replace(rsi,daily=2)
        books={}
        pairs=[]
        for k,s in (('B',a.opening),('live',source(a,rise(a)))):
            books[k]=[s,arm]
            books[k+'5']=[select(s,t,np.full(len(t),.5),'count'),arm]
            for mode in ('ridge','lag','five','wide'):
                for how in ('count','gate'):
                    name=k+'_'+mode+'_'+how
                    books[name]=[select(s,t,pred[mode],how),arm]
                    pairs.append((name,'live'))
                    if how=='count':pairs.append((name,k+'5'))
        compare(db,books,('prior','test','since',('20260101','20261214')),'pulse',
                group=tag,control='B',pairs=pairs)
