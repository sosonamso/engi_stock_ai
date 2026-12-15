"""Outcome checks for the signed-off models. No selection in this module."""
from dataclasses import replace
import numpy as np

from ..evaluate import emit
from ..four_windows import stats, windows
from ..account import Costs, simulate
from ..stages import check_b
from .book import Strategy, Execution, TESTS, replay, record
from .robustness import window_rows,perturb

PERIODS={'dev':(2016,2023),'whole':(2016,2026),'main':(2022,2026),
         'test':(2024,2026),'newEarly':(2024,2025),'pre':(2022,2025),
         'start19':(2019,2026),'prior':(2016,2025),'deep':(2016,2019)}
CORE=['whole','main','test']
CASES={**TESTS,'small':Execution(Costs(slip=.001,through=.001),.05,.003),
       'openCost':Execution(Costs(slip=.002,through=.002),.05,.005),
       'steep':Execution(Costs(slip=.005,through=.002,cut=1.)),
       'caponly':Execution(participation=.005)}


def circular_sum(x,block,reps,seed):
    """Draw paired contiguous blocks with wraparound. Match the path length exactly."""
    n,m=x.shape
    full,tail=divmod(n,block)
    assert full>=1
    rng=np.random.default_rng(seed)
    prefix=np.vstack((np.zeros(m),np.cumsum(np.vstack([x,x[:block]]),axis=0)))
    points=rng.integers(0,n,(reps,full+int(tail>0)))
    bank=prefix[block:block+n]-prefix[:n]
    values=bank[points[:,:full]].sum(1)
    if tail:
        last=points[:,-1]
        values+=prefix[last+tail]-prefix[last]
    return values


def compare_returns(day_log,duration,block,reps=12000):
    """Simultaneous deviations for a small frozen family of differences in pp."""
    raw=100*np.expm1(day_log.sum(0)/duration)
    delta=raw[1:]-raw[0]
    simulated=100*np.expm1(circular_sum(day_log,block,reps,731101+block+len(day_log))/duration)
    variation=simulated[:,1:]-simulated[:,0:1]
    sd=np.std(variation,axis=0,ddof=1)
    values=np.abs(variation-delta)/np.where(sd>1.e-10,sd,np.inf)
    critical=np.quantile(values.max(1),.95)
    return [dict(diff=point,low=point-s*critical,high=point+s*critical,
                 marginal=np.percentile(variation[:,j],[2.5,97.5]),
                 positive=100*(variation[:,j]>0).mean()) for j,(point,s) in enumerate(zip(delta,sd))]


def matched_returns(label,condition,results):
    keys=list(results)
    assert keys[0]=='B'
    matrix=np.column_stack([np.log1p(r.series()) for r in results.values()])
    for block in (20,60,120):
        estimates=compare_returns(matrix,results['B'].length,block)
        for k,estimate in zip(keys[1:],estimates):
            emit('fCI',period=label,test=condition,block=block,mode=k,**estimate)


def monthly(db,r):
    dates=db.dates[r.t0:r.last+1]
    ends=[i+1 for i,d in enumerate(dates) if i==len(dates)-1 or dates[i+1][:6]!=d[:6]]
    return r.nav[ends]/r.nav[0]


def stress_cuts(db,label,books,condition):
    ref=books['B']
    x=np.log(np.r_[1.,monthly(db,ref)])
    base=np.diff(x)
    for k,book in books.items():
        if k=='B':continue
        raw=np.diff(np.log(np.r_[1.,monthly(db,book)]))
        diff=raw-base
        top=np.argsort(-diff)
        pairs=[]
        for n in (1,2,3):
            rest=top[n:]
            pairs.append(100*np.expm1([base[rest].sum(),raw[rest].sum()]))
        emit('fCut',period=label,test=condition,mode=k,months=len(base),better=(diff>1e-10).sum(),
             baseDown=(base<0).sum(),betterDown=((base<0)&(diff>1e-10)).sum(),remove=pairs,
             bestGap=100*np.expm1(diff.max()),worstGap=100*np.expm1(diff.min()))


def distribution(db,book,period,code):
    trades=book.trades
    if len(trades)<10:return
    v=np.array([x.pnl for x in trades])
    counter=book.block_stats()
    groups=np.add.reduceat(counter[:,0],np.arange(0,len(counter),20))
    sim=circular_sum(counter,20,8000,6104+len(counter))
    active=sim[:,0]>0
    count,wins,profit,loss=sim[active].T
    emit('fTrade',mode=code,period=period,win=np.percentile(wins/count*100,[2.5,97.5]),
         avg=np.percentile(100*(profit-loss)/count,[2.5,97.5]),
         grouped=(groups>0).sum(),big=(v<=-.12).sum(),
         tail=np.percentile(100*v,[1,5,10,25,75,90,95,99]),
         soldAtOpen=sum(u.reason in ('rotate','reduce','stop') for u in trades))


def compare(db,books):
    assert list(books)[0]=='B'
    for period,years in {**PERIODS,**{str(y):(y,y) for y in range(2016,2027)}}.items():
        span=db.span(*years)
        scenarios=CASES if period in CORE else {k:TESTS[k] for k in ('std','strict')}
        for test,costs in scenarios.items():
            results={k:replay(db,v,span,costs) for k,v in books.items()}
            if period=='main' and test=='std':
                check_b(results['B'])
            if period in CORE and test in ('std','strict','hard','cost','lag'):
                if test!='strict':
                    ref=simulate(db,books['B'].orders,years,costs=costs.costs)
                    np.testing.assert_allclose(results['B'].nav,ref.nav,rtol=0,atol=1.e-5)
            for k,r in results.items():
                data=record(r)
                if (period in CORE or period=='dev') and test in ('std','strict'):
                    data['month']=monthly(db,r)
                if period in CORE and test=='std':
                    distribution(db,r,period,k)
                emit('fResult',mode=k,period=period,test=test,**data)
            if period in CORE and test in ('std','strict'):
                matched_returns(period,test,results)
                stress_cuts(db,period,results,test)
    print('CONFIRMED_PATHS',len(books),flush=True)

def fresh_starts(db,books):
    """Starts all reset cash. Never conflate overlapping windows with independent trials."""
    for months in (3,6,12,24):
        spans=windows(db.dates,months,first='201601',through='202611')
        start=np.array([db.year[a] for a,b in spans])
        for k,spec in books.items():
            values=window_rows(db,spec,spans)
            if k=='B':ref=values
            for label in CORE:
                sel=start>=PERIODS[label][0]
                emit('fRestart',mode=k,months=months,period=label,test='std',**stats(values[sel],ref[sel]))
            if k in ('B','HP'):
                fixed=window_rows(db,spec,spans,execution=TESTS['strict'])
                if k=='B':strict_ref=fixed
                for label in CORE:
                    sel=start>=PERIODS[label][0]
                    emit('fRestart',mode=k,months=months,period=label,test='strict',
                         **stats(fixed[sel],strict_ref[sel]))
    for period in CORE:
        y=PERIODS[period]
        span=db.span(*y)
        random=np.random.default_rng(3985).uniform(size=(60,db.days))<.05
        for k,spec in books.items():
            perturb(db,k,spec,span,random)
            for capital in [1.e7,1.e8,3.e8]:
                for limit in [.003,.005,.01]:
                    price=replace(CASES['strict'],participation=limit)
                    r=replay(db,spec,span,price,capital)
                    m=r.metrics()
                    emit('fCapacity',mode=k,period=period,capital=capital,rate=limit,
                         **{v:m[v] for v in ('total','cagr','dd','n','avg','exposure')})
    print('CONFIRMED_STARTS',len(books),flush=True)


def simple_controls(db,books,tag,baseline_names):
    """Do the names add incremental value at the same dates and budget?
    Replace just the ranking and keep each date's number of eligible orders.
    """
    candidate=books[tag]
    for name,order in baseline_names.items():
        policy=replace(candidate,orders=[a[:len(b)] for a,b in zip(order,candidate.orders,strict=True)])
        for period in CORE:
            span=db.span(*PERIODS[period])
            for test in ('std','strict'):
                r=replay(db,policy,span,CASES[test])
                emit('fMechanism',mode=name,period=period,test=test,**record(r))

def matched_pools(db,rows):
    """Construct risk/liquidity matched candidate pools before any forward outcome.
    Bins are quintiles of contemporaneous ATR/close and turnover ranks.
    """
    saved=[]
    distance=[]
    for t,group in enumerate(rows):
        if not group:
            saved.append([])
            continue
        s=db.sl(t)
        score=db.z[s][:,[32,44]]
        bucket=np.floor((score+1)*2.5)
        tier=bucket[:,0]*5+bucket[:,1]
        outside=np.ones(len(tier),bool)
        outside[np.asarray(group)-s.start]=False
        assert outside.sum()>=len(group)
        day=[]
        for i in group:
            k=i-s.start
            candidates=np.flatnonzero(outside & (tier==tier[k]))
            # If the bin cannot supply enough different names, expand by
            # rank distance, not future trading status.
            dist=((score-score[k])**2).sum(1)
            m=len(group)
            if len(candidates)<m:
                other=np.flatnonzero(outside)
                pool=other[np.argsort(dist[other],kind='stable')[:m]]
                candidates=np.unique(np.r_[candidates,pool])
            distance.append(np.sqrt(dist[candidates]).mean())
            day.append(candidates+s.start)
        saved.append(day)
    return saved,float(np.mean(distance))


def draw_names(pools,rng):
    rows=[]
    for day in pools:
        order=[]
        for possible in day:
            j=int(rng.integers(len(possible)))
            if possible[j] in order:
                valid=[i for i in possible if i not in order]
                ix=int(valid[int(rng.integers(len(valid)))])
            else:
                ix=int(possible[j])
            order.append(ix)
        rows.append(order)
    return rows


def placebo(db,spec,trials=180):
    """A stock-choice diagnostic. The strategy must not use preassigned hot flags."""
    pools,dist=matched_pools(db,spec.orders)
    rng=np.random.default_rng(32531)
    fields='cagr dd win avg exposure'.split()
    for test in ['std','strict']:
        raw={}
        for j in range(trials+1):
            alt=spec if j==0 else replace(spec,orders=draw_names(pools,rng))
            for period in CORE:
                result=replay(db,alt,db.span(*PERIODS[period]),CASES[test])
                m=result.metrics()
                raw.setdefault(period,[]).append([m[k] for k in fields])
        for period,items in raw.items():
            actual=np.array(items[0])
            group=np.array(items[1:])
            emit('fPlacebo',test=test,period=period,trials=trials,averageRankDistance=dist,
                 actual=actual,fields=fields,q=np.percentile(group,[2.5,50,97.5],axis=0),
                 atLeast=(group[:,0]>=actual[0]).sum(),
                 both=((group[:,0]>=actual[0])&(group[:,1]>=actual[1])).sum())
