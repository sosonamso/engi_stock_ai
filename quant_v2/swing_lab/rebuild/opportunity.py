"""An exploratory, prequential estimate of absolute opportunity.

Strictly through 2023. No access to the realized returns of an unfinished pick.
There is one decision rule, defined before the study. Measure calibration
separately from a realized cash account.
"""
import numpy as np
from ..data import HOLD
from ..evaluate import emit
from .common import train,truncate,states,allow,development,DEV
from .paths import close_inputs
from .horizon_fit import basis,fit,outcomes,OBJECTIVES
from .book import Strategy,TESTS,replay
from .settlement import reconcile
from .robustness import dev_checks
from .frozen import confirm

PRIMARY='margin'


def estimate_log(db,first=2014,cache=None):
    """Annual frozen model. P is reconstructed alongside the log-utility forecast."""
    assert db.year.max()<=2023
    histories={}
    delayed={}
    last=0
    nobs=0
    results=np.full((db.n,len(OBJECTIVES)+1),np.nan,dtype='f4')
    for t,year in enumerate(db.year):
        if year<2011 or db.ptr[t+1]-db.ptr[t]<2:continue
        if t-HOLD in delayed:
            old,z=delayed.pop(t-HOLD)
            ok,y=outcomes(db,old)
            if ok is not None:
                values=np.log1p(np.clip(db.net[db.sl(old)][ok],-.95,.30))
                y=np.column_stack([y,values-values.mean()])
                x=basis(z[ok],db.breadth[old])
                x-=x.mean(0)
                if year not in histories:
                    histories[year]=[np.zeros((x.shape[1],x.shape[1])),np.zeros((x.shape[1],y.shape[1]))]
                histories[year][0]+=x.T@x/len(x)
                histories[year][1]+=x.T@y/len(x)
                nobs+=len(x)
        extra,_,npath=(close_inputs(db,t) if cache is None else cache(t))
        sl=db.sl(t)
        design=np.column_stack([db.z[sl],extra])
        delayed[t]=t,design
        if year<first:continue
        if last!=year:
            use=[k for k in sorted(histories) if k<year]
            assert use and max(use)<year
            gram,rhs=[sum(2**(-(year-1-k)/3)*histories[k][j] for k in use) for j in (0,1)]
            coef=fit(gram,rhs,design.shape[1],db.z.shape[1],npath,('union',))
            last=year
        results[sl]=basis(design,db.breadth[t])@coef
    assert np.isfinite(results[db.year[db.t]>=first]).all()
    print('REBUILD_LOG',db.dates[-1],nobs,flush=True)
    return results[:,OBJECTIVES.index('payoff')],results[:,-1]


def environments(db):
    st=states(db)
    size=db.days
    median_vol=np.zeros(size)
    dispersion=np.zeros(size)
    for t in range(size):
        x=db.x[db.sl(t)]
        if len(x):
            median_vol[t]=np.median(x[:,32])
            q1,q3=np.percentile(x[:,0],[25,75])
            dispersion[t]=q3-q1
    return np.column_stack([st['fast'],st['slow'],st['move'],median_vol,dispersion])


def neighbors(obs,months,history,t):
    """At most one analogue per month, with ties going to the earlier session."""
    assert len(history)>=12 and np.max(history)+HOLD<t
    prev=obs[history]
    scale=prev.std(0)
    d=((prev-obs[t])/np.maximum(scale,1e-8))**2
    order=np.argsort(d.sum(1),kind='stable')
    k=max(12,int(np.sqrt(len(history))))
    choices={}
    for j in history[order]:
        choices.setdefault(months[j],j)
        if len(choices)==k:break
    chosen=np.array(list(choices.values()))
    assert chosen.max()+HOLD<t
    return chosen


def estimate_day(obs,months,y,t):
    mature=np.arange(len(y))+HOLD<t
    hist=np.flatnonzero(mature&np.isfinite(y[:,0]))
    if len(hist)<12:raise ValueError('warmup')
    chosen=neighbors(obs,months,hist,t)
    if len(chosen)<12:raise ValueError('month count')
    selected=y[chosen]
    return np.r_[selected.mean(0),selected[:,0].std(ddof=1)/np.sqrt(len(chosen)),
                 y[hist].mean(0),len(chosen)]


def observations(db,raw):
    y=np.full((db.days,2),np.nan)
    for t,row in enumerate(raw):
        if not row or t+HOLD>=db.days:continue
        r=db.net[row]
        # A selection that has no observed 20-session fill is credited with
        # no gain. Only the separate account represents executable exits.
        y[t]=[np.nan_to_num(r,nan=0.).mean(),np.mean(r>0)]
    return y


def record_calibration(db,raw,y,forecast):
    sample=np.array([bool(r) for r in raw])&(db.year>=2016)&np.isfinite(y[:,0])
    truth=y[sample]
    pred=forecast[sample]
    assert np.isfinite(pred).all()
    edge=pred[:,0]-pred[:,2]
    yes=edge>0
    report={}
    for key,mask in [('all',np.ones(len(yes),bool)),('take',yes),('wait',~yes)]:
        x=pred[mask]
        t=truth[mask]
        if not len(t):continue
        report[key]=dict(n=len(t),pred=x[:,:2].mean(0)*100,actual=t.mean(0)*100,
            margin=100*x[:,2].mean(),neighbors=x[:,-1].mean(),
            rmse=100*np.sqrt(np.mean((x[:,:2]-t)**2,axis=0)),
            constant=100*np.sqrt(np.mean((x[:,3:5]-t)**2,axis=0)))
    emit('hCalibration',statistics=report,years=[2016,2023],
        corr=[np.corrcoef(truth[:,i],pred[:,i])[0,1] for i in range(2)])
    for year in range(2016,2024):
        when=db.year[sample]==year
        for name,select in [('take',when&yes),('wait',when&~yes)]:
            if select.any():
                emit('hYear',year=year,mode=name,n=select.sum(),
                    expected=100*pred[select,:2].mean(0),actual=100*truth[select].mean(0))
    return sample


def experiment(db,p,logscore):
    assert db.year.max()==2023 and db.first==2016
    prior_first=db.first
    try:
        db.first=2014
        all_rows=db.top(logscore)
    finally:
        db.first=prior_first
    base=db.top(db.base)
    live=db.top(logscore)
    raw=observations(db,all_rows)
    months=np.array([d[:6] for d in db.dates])
    x=environments(db)
    forecast=np.full((db.days,6),np.nan)
    for t,row in enumerate(live):
        if row:forecast[t]=estimate_day(x,months,raw,t)
    take=forecast[:,0]>forecast[:,2]
    record_calibration(db,all_rows,raw,forecast)
    p_orders=db.top(p)
    books={'B':Strategy(base),'P':Strategy(p_orders),'log':Strategy(live),
           'margin':Strategy(allow(live,take)),'marginB':Strategy(allow(base,take)),
           'marginP':Strategy(allow(p_orders,take))}
    return books,take


def study(db):
    truncate(db)
    train(db)
    p,logscore=estimate_log(db)
    books,take=experiment(db,p,logscore)
    confirm(db,{k:books[k] for k in ['B','P']})
    development(db,'expectedLog',books)
    dev_checks(db,books)
    idx=np.flatnonzero((db.year>=2016)&db.allowed)
    rng=np.random.default_rng(2916)
    # Timing placebo only. Rotate the sequence inside each calendar year
    # over dates already eligible for B. No rotated series can be a live rule.
    groups=[idx[db.year[idx]==i] for i in range(2016,2024)]
    for j in range(101):
        mask=take.copy()
        if j:
            for group in groups:
                mask[group]=np.roll(take[group],int(rng.integers(1,len(group))))
        assert mask.sum()==take.sum()
        spec=Strategy(allow(books['log'].orders,mask))
        for test in ['std','strict']:
            result=replay(db,spec,db.span(*DEV['dev']),TESTS[test])
            if j==0:reconcile(db,result,TESTS[test])
            m=result.metrics()
            emit('hRandom',trial=j,test=test,**{k:m[k] for k in ['cagr','dd','n','exposure']})
    print('REBUILD_FUTURE_EXCLUDED',db.dates[-1],PRIMARY,flush=True)
