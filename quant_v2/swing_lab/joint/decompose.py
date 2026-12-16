"""Follow-up attribution, suggested by pooled and same-date EV comparisons."""
import numpy as np
from ..data import HOLD
from ..network import SEEDS, expected
from ..head_to_head import FRESH
from ..shortlist import prepare, make_tables, train_years
from ..stages import low_atr, gated
from ..evaluate import emit
from ..rebuild.book import replay, record, TESTS, Strategy
from ..rebuild.settlement import reconcile
from ..rebuild.validation import circular_sum
from .accounts import MAIN, FIELDS, effects

PERIODS = dict(**MAIN, pre=(2022,2025), early=(2019,2021))


def correlation(x,y):
    x,y = np.ravel(x),np.ravel(y)
    if np.std(x)<1.e-12 or np.std(y)<1.e-12:
        return np.nan
    return np.corrcoef(x,y)[0,1]


def components(x,year):
    """Equal rows per date within an analysis. Year is used in attribution only."""
    if (x.ndim!=2 or len(x)!=len(year) or not np.isfinite(x).all()):
        raise ValueError('balanced valid panel required')
    center = x.mean()
    date = x.mean(1,keepdims=True)
    annual = np.empty_like(date,dtype=float)
    for y in np.unique(year):
        annual[year==y] = date[year==y].mean()
    return annual-center, date-annual, x-date


def decomposition(x,y,year):
    px,py = components(x,year),components(y,year)
    sx,sy = np.std(x),np.std(y)
    if min(sx,sy)<1.e-12:
        raise ValueError('constant outcomes')
    split = [np.mean(a*b)/(sx*sy) for a,b in zip(px,py)]
    prediction = [np.mean(a*a)/(sx*sx) for a in px]
    actual = [np.mean(b*b)/(sy*sy) for b in py]
    pooled = correlation(x,y)
    np.testing.assert_allclose([sum(split), sum(prediction), sum(actual)], [pooled,1.,1.], atol=1.e-9)
    return dict(n=len(x),size=x.size,pooled=pooled,contribution=split,
                component=[correlation(a,b) for a,b in zip(px,py)],
                prediction=prediction,actual=actual,calendar=correlation(x.mean(1),y.mean(1)),
                observed=y.mean(),forecast=x.mean(),rmse=np.sqrt(np.mean((x-y)**2)),
                daily=np.sqrt(np.mean((x.mean(1)-y.mean(1))**2)))


def intervals(x,y,time,span,block,reps=12000):
    """Keep all stocks of a day together and use all sessions, including no-signal days."""
    a,z=span
    dx,dy = x.mean(1,keepdims=True),y.mean(1,keepdims=True)
    def daily(u,v):
        return np.column_stack([u.mean(1),v.mean(1),(u*u).mean(1),(v*v).mean(1),(u*v).mean(1)])
    sums=np.zeros((z-a+1,16))
    sums[time-a]=np.column_stack([np.ones(len(time)),daily(x,y),daily(dx,dy),daily(x-dx,y-dy)])
    b=circular_sum(sums,block,reps,261216+len(sums)+block)
    b=b[b[:,0]>0]
    values=(b[:,1:]/b[:,:1]).reshape(-1,3,5)
    x1,y1,x2,y2,xy=values.transpose(2,0,1)
    scale=np.sqrt(np.maximum(0,x2-x1*x1)*np.maximum(0,y2-y1*y1))
    with np.errstate(divide='ignore',invalid='ignore'):
        corr=np.where(scale>1.e-10,(xy-x1*y1)/scale,np.nan)
    return np.nanpercentile(corr,[2.5,97.5],axis=0)


def diagnostic(db, table, ev, safe, seed):
    ids=table.indices.reshape(-1,10)
    times=table.t[::10]
    keep=np.array([[j in safe[t] for j in row] for t,row in zip(times,ids)])
    assert np.all(keep.sum(1)==8)
    forecasts=100*ev.reshape(-1,10)
    realized=100*db.net[ids]
    for w,yrs in PERIODS.items():
        a,z=db.span(*yrs)
        live=(times>=a)&(times+HOLD<=z)&np.isfinite(realized).all(1)
        for pool in ('B','low8'):
            def view(m):
                return (m if pool=='B' else m[keep].reshape(len(m),8))[live]
            x,y=view(forecasts),view(realized)
            t=times[live]
            summary=decomposition(x,y,db.year[t])
            for block in (20,60,120):
                summary['ci'+str(block)] = intervals(x,y,t,(a,z),block)
            emit('dMoments',mode=pool,seed=seed,period=w,**summary)
            if w=='main':
                for yr in sorted(set(db.year[t])):
                    xx,yy=x[db.year[t]==yr],y[db.year[t]==yr]
                    if len(xx)<10:continue
                    emit('dYear',mode=pool,seed=seed,year=yr,n=len(xx),forecast=xx.mean(),avg=yy.mean(),
                         pooled=correlation(xx,yy),calendar=correlation(xx.mean(1),yy.mean(1)),
                         within=correlation(xx-xx.mean(1,keepdims=True),yy-yy.mean(1,keepdims=True)))


def calendar(db, table, ev):
    """This prediction rule depends only on forecasts and timestamps."""
    live = db.year[table.t[::10]]>=2019
    pred=ev.reshape(-1,10)[live]
    if not np.isfinite(pred).all():
        raise ValueError('missing forecast')
    mask=np.zeros(db.days,bool)
    mask[table.t[::10][live]]=pred.mean(1)>0.
    return mask


def account_study(db, top, low, mask, seed):
    books=dict(B=Strategy(top), low8=Strategy(low), evTime=Strategy(gated(top,mask)),
               evLow=Strategy(gated(low,mask)))
    pairs=[('evTime','B'),('evLow','low8'),('evLow','B')]
    for w,years in PERIODS.items():
        a,z=db.span(*years)
        for test in ('std','strict','cost','lag','hard','mature'):
            results={}
            for name,spec in books.items():
                r=replay(db,spec,(a,z),TESTS[test])
                results[name]=r
                m=record(r)
                reconcile(db,r,TESTS[test])
                emit('dAccount',seed=seed,period=w,test=test,mode=name,
                     **{k:m[k] for k in FIELDS})
            if test in ('std','strict'):
                x=np.column_stack([np.log1p(r.series()) for r in results.values()])
                for row in effects(x,results['B'].length,list(books),pairs,60):
                    emit('dPair',seed=seed,period=w,test=test,**row)
        emit('dDays',seed=seed,period=w,candidates=sum(bool(day) for day in top[a:z]),allowed=mask[a:z].sum())


def control(db,top,mask,seed,reps=250):
    idx=np.array([t for t,row in enumerate(top[:-1]) if row and db.year[t]>=2019])
    groups=[idx[db.year[idx]==year] for year in np.unique(db.year[idx])]
    rng=np.random.default_rng(340191)
    scores={(w,test):[] for w in ('main','full') for test in ('std','strict')}
    for j in range(reps+1):
        m=mask.copy()
        if j:
            for g in groups:
                m[g]=np.roll(mask[g],rng.integers(len(g)))
        plan=Strategy(gated(top,m))
        for (w,test),history in scores.items():
            r=replay(db,plan,db.span(*PERIODS[w]),TESTS[test])
            history.append(r.metrics()['cagr'])
    for (w,test),values in scores.items():
        trial=np.array(values[1:])
        emit('dNull',seed=seed,period=w,test=test,trials=reps,actual=values[0],
             above=(trial>=values[0]).sum(),dist=np.percentile(trial,[2.5,50,97.5]))


def study(db):
    assert db.dates[-1]=='20261214' and db.n==2212879
    top=prepare(db)
    low=low_atr(db,top)
    table,_=make_tables(db,top)
    for seed,init in [('reference',SEEDS),('fresh',FRESH)]:
        pred,_,_=train_years(db,table,('lstm',),seeds=init,prefix=seed)
        ev=expected(pred['lstm'])[0]
        mask=calendar(db,table,ev)
        diagnostic(db,table,ev,low,seed)
        account_study(db,top,low,mask,seed)
        control(db,top,mask,seed)
    print('DECOMPOSITION_OK',flush=True)
