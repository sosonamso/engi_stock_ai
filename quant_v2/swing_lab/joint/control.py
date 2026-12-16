"""Post-result controls for exposure and date choice, no changes to earlier studies."""
import numpy as np

from ..evaluate import emit
from ..four_windows import stats, windows
from ..rebuild.book import TESTS, Strategy, replay, record
from ..rebuild.settlement import reconcile
from ..shortlist import make_tables, prepare
from ..stages import low_atr
from ..universe import train_universe
from .accounts import FIELDS
from .reserve import recipes, replay_cap, PERIODS, Plan

PAIRS = [('reserve','flat8'),('reserve','B'),('reserve','cap8'),('flat8','B'),
         ('switch','low8'),('switch','B'),('low8','B')]


def paths(day_log):
    """Return total log growth and deepest peak-to-trough log return per trial."""
    wealth = np.cumsum(day_log,axis=1)
    high = np.maximum.accumulate(np.maximum(wealth,0.),axis=1)
    return wealth[:,-1,:], (wealth-high).min(1)


def contrasts(data, years, keys, block=60, reps=12000):
    """Paired circular trials, retaining the temporal order inside each block."""
    n=len(data)
    rng=np.random.default_rng(170340+block+n)
    ix=np.asarray([[keys.index(i),keys.index(j)] for i,j in PAIRS])
    def measure(arr):
        g,dd=paths(arr)
        values=100*np.expm1(np.stack((g/years,dd),axis=-1))
        return values[:,ix[:,0]]-values[:,ix[:,1]]
    obs=measure(data[None])[0]
    length=(n+block-1)//block
    deltas=[]
    for start in range(0,reps,96):
        m=min(96,reps-start)
        offsets=rng.integers(0,n,(m,length,1))
        take=(offsets+np.arange(block)).reshape(m,-1)[:,:n] % n
        deltas.append(measure(data[take]))
    sample=np.concatenate(deltas)
    assert sample.shape==(reps,len(PAIRS),2)
    sd=np.std(sample,axis=0,ddof=1)
    dev=np.abs(sample-obs)/np.where(sd>1.e-10,sd,np.inf)
    margin=np.quantile(dev.max((1,2)),.95)*sd
    for k,(name,bench) in enumerate(PAIRS):
        yield dict(mode=name,control=bench,diff=obs[k],lo=obs[k]-margin[k],
                   hi=obs[k]+margin[k],pointwise=np.percentile(sample[:,k],[2.5,97.5],axis=0),
                   both=(sample[:,k].min(1)>0).mean())


def methods(top,low,both):
    choices=recipes(top,low,both)
    return dict(B=Strategy(top),flat8=Strategy(top,.08),cap8=choices['cap8'],
                reserve=choices['reserve'],switch=choices['switch'],low8=Strategy(low))


def run_one(db,plan,span,test):
    if isinstance(plan,Plan):
        return replay_cap(db,plan,span,test)
    return replay(db,plan,span,TESTS[test])


def accounts(db,plans):
    for w,period in {**PERIODS,'full':(2019,2026)}.items():
        span=db.span(*period)
        for case in ('std','strict','cost','lag','hard','mature'):
            books={}
            for k,plan in plans.items():
                r=run_one(db,plan,span,case)
                gap=reconcile(db,r,TESTS[case])['gap']
                books[k]=r
                m=record(r)
                emit('cAccount',test=case,period=w,mode=k,gap=gap,
                     **{field:m[field] for field in FIELDS})
            if w in ('main','all') and case in ('std','strict'):
                x=np.column_stack([np.log1p(r.series()) for r in books.values()])
                for block in (20,60,120):
                    for row in contrasts(x,books['B'].length,list(plans),block):
                        emit('cPair',period=w,test=case,block=block,**row)
    print('CASH_ACCOUNTS_OK',flush=True)


def restart(db,plans):
    spans=windows(db.dates,12,first='201601')
    years=np.array([db.year[t] for t,z in spans])
    for case in ('std','strict'):
        info={}
        for k,plan in plans.items():
            values=[]
            for span in spans:
                r=run_one(db,plan,span,case)
                nav=r.nav
                values.append([100*(nav[-1]/nav[0]-1),100*(nav/np.maximum.accumulate(nav)-1).min(),
                               len(r.trades),100*r.exposure.mean()])
            info[k]=np.array(values)
        for w,start in [('all',2016),('main',2022),('late',2024)]:
            use=years>=start
            for k,c in PAIRS:
                emit('cRoll',period=w,mode=k,control=c,test=case,**stats(info[k][use],info[c][use]))
    print('CASH_RESTARTS_OK',flush=True)


def shuffle(db,top,low,both,reps=250):
    ids=np.flatnonzero([bool(row) for row in top[:-1]])
    groups=[ids[db.year[ids]==yr] for yr in np.unique(db.year[ids])]
    rng=np.random.default_rng(6201650)
    tests={(w,c):[] for w in ('main','all') for c in ('std','strict')}
    for k in range(reps+1):
        mask=both.copy()
        if k:
            for g in groups:
                mask[g]=np.roll(both[g],rng.integers(len(g)))
        plan=recipes(top,low,mask)['switch']
        for (w,case),bank in tests.items():
            r=replay_cap(db,plan,db.span(*PERIODS[w]),case)
            m=r.metrics()
            bank.append([m['cagr'],m['dd'],m['exposure']])
    for (w,case),bank in tests.items():
        x=np.asarray(bank)
        above=x[1:]>=x[0]
        emit('cNull',period=w,test=case,n=reps,actual=x[0],above=above.sum(0),
             both=above[:,:2].all(1).sum(),dist=np.percentile(x[1:],[2.5,50,97.5],axis=0))
    print('CASH_CONTROLS_OK',flush=True)


def study(db):
    assert db.dates[-1]=='20261214' and db.n==2212879
    top=prepare(db)
    low=low_atr(db,top)
    table,daily=make_tables(db,top)
    both=np.array([bool(row) for row in top])
    for name in ('mlp','lstm'):
        p,_,_=train_universe(db,table,name,None,'market',first=2016)
        assert np.isfinite(p).all()
        both[daily.t]&=p.reshape(-1,10).max(1)>=.60
    a,z=db.span(2022,2026)
    assert both[a:z].sum()==92
    plans=methods(top,low,both)
    accounts(db,plans)
    restart(db,plans)
    shuffle(db,top,low,both)
    print('CASH_FINISHED',flush=True)
