"""Negative controls for the timing and size experiments, using existing rules.

Fixed controls. In each eligible year rotate both timing masks by the same
offset to preserve their overlap and dependence in eligible-day time. Never
re-use a placebo as a strategy. The last date cannot generate an executable
trade, so it is kept out of the rolls. The permanent 3% and 9% caps are
round-number approximations, not fitted or ex-post rescaled daily returns.
"""
import numpy as np
from .shortlist import prepare,make_tables,train_years
from .network import expected
from .stages import execute,describe,gated,low_atr,COSTS
from .volatility import partition
from .hybrid import ranked_rows
from .universe import train_universe
from .evaluate import emit
from .vintage import COMPARE

FIELDS=('cagr','dd','exposure','n','win','avg','sharpe','total')
WINDOWS=('main','full','long')


def roll_pair(masks,groups,rng):
    z=np.zeros_like(masks,dtype=bool)
    for group in groups:
        if len(group):
            z[group]=np.roll(masks[group],rng.integers(len(group)),axis=0)
    return z


def dates(year,top):
    allowed=np.flatnonzero([bool(x) for x in top[:-1]])
    return [allowed[year[allowed]==y] for y in np.unique(year[allowed])]


def record(mode,w,actual,dist):
    v=np.asarray(actual)
    d=np.asarray(dist)
    assert np.isfinite(v).all() and np.isfinite(d).all()
    emit('placebo',mode=mode,period=w,trials=len(d),fields=FIELDS,actual=v,
         dist=np.percentile(d,[2.5,50,97.5],axis=0),above=(d>=v).sum(0))


def metrics(r):
    m=r.metrics()
    return np.asarray([m[k] for k in FIELDS])


def random_caps(db,top,flags,n=250):
    """Cut two random caps to 5%. Nomination order and counts are identical."""
    pool=np.asarray([row for row in top if row])
    rng=np.random.default_rng(21719)
    d=[]
    unit=np.full(db.n,.10)
    for i in range(n+1):
        unit.fill(.10)
        if not i:
            unit[flags]=.05
        else:
            order=rng.random(pool.shape).argsort(1)[:,:2]
            unit[np.take_along_axis(pool,order,1)]=.05
        d.append(metrics(execute(db,top,'main',unit=unit.__getitem__)))
    record('halfSize','main',d[0],d[1:])


def simulate_rotations(db,top,safe,masks,n=500):
    groups=dates(db.year,top)
    test=masks.copy()
    test[-1]=False
    rng=np.random.default_rng(21612)
    assert np.all(test[~np.array([bool(row) for row in top])]==False)
    values={w:[] for w in ('main','long')}
    for j in range(n+1):
        rotated=roll_pair(test,groups,rng) if j else test
        assert np.array_equal(rotated.sum(0), test.sum(0))
        orders=[gated(safe,p)for p in rotated.T]
        for w,rows in values.items():
            if w=='long' and j>250:
                continue
            a,b=[metrics(execute(db,seq,w))for seq in orders]
            rows.append([a,b,b-a])
        if j and j%100==0:
            print('CALENDAR_CONTROLS',j,flush=True)
    for w,values_ in values.items():
        for name,trial in zip(('mlp','lstm','gap'),np.array(values_).transpose(1,0,2)):
            record(name,w,trial[0],trial[1:])


def replay(db,name,orders,task,*,unit=None,windows=WINDOWS):
    for w in windows:
        a,b=db.span(*COMPARE[w])
        for scenario in COSTS:
            r=execute(db,orders,w,scenario,unit=unit)
            emit('result',mode=name,task=task,period=w,test=scenario,exitRule='all15',
                 signalDays=sum(bool(row) for row in orders[a:b]),
                 **describe(db,r,scenario=='std'))


def matched_control(db):
    top=prepare(db)
    safe=low_atr(db,top)
    high=partition(db,top)
    low=np.zeros_like(high)
    for row in low_atr(db,top,2):
        if row:
            low[row]=True
    replay(db,'B',top,'size')
    replay(db,'flat9',top,'size',unit=.09)
    replay(db,'halfSize',top,'size',unit=lambda j:.05 if high[j] else .10)
    replay(db,'halfLow',top,'size',unit=lambda j:.05 if low[j] else .10)
    replay(db,'flat3',safe,'size',unit=.03)
    stocks,daily=make_tables(db,top)
    market={}
    masks=np.zeros((db.days,2),bool)
    for col,kind in enumerate(('mlp','lstm')):
        p,_,_=train_universe(db,stocks,kind,None,'market',first=2016)
        assert np.isfinite(p).all()
        market[kind]=p
        masks[daily.t,col]=p.reshape(-1,10).max(1)>=.60
        replay(db,kind,gated(safe,masks[:,col]),'timed')
    selected=masks[:,1]
    nets,_,_=train_years(db,stocks,('mlp','lstm','gru'))
    choices={'safe':safe,'B5':[row[:5]for row in top]}
    for k,raw in nets.items():
        choices[k+'_5']=ranked_rows(stocks,raw[:,0],db.days)
    choices['lstm_ev']=ranked_rows(stocks,expected(nets['lstm'])[0],db.days)
    choices['lstm_60']=ranked_rows(stocks,nets['lstm'][:,0],db.days,10,.60)
    for name,rows in choices.items():
        replay(db,name,gated(rows,selected),'duel_lstm',windows=('main','full'))
    from .four_windows import compare_windows
    compare_windows(db,top,safe,high,masks,stocks,market,nets['lstm'],choices['lstm_ev'])
    random_caps(db,top,high)
    simulate_rotations(db,top,safe,masks)
