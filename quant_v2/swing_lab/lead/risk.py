"""Follow the hot pair across time, ranks, trades and actual cash at risk."""
from dataclasses import replace
import numpy as np

from ..evaluate import emit
from ..stages import low_atr
from ..shortlist import prepare
from ..rebuild.book import Strategy, TESTS, replay, record
from ..rebuild.settlement import reconcile
from ..rebuild.validation import circular_sum, monthly
from ..joint.accounts import effects
from .statistics import PERIODS, YEARS
from .signals import leadership

STRESS = dict(strict=TESTS['strict'], hard=TESTS['capped'],
              mature=replace(TESTS['strict'],mature=True),
              small=replace(TESTS['strict'],participation=.001),
              delay=replace(TESTS['strict'],costs=replace(TESTS['strict'].costs,lag=2)))
CUTS = np.array([.05,.06,.08,.10,.12])


def alternatives(db, top, trend):
    safe = low_atr(db,top)
    hot = {i for t,row in enumerate(top) for i in row if i not in safe[t]}
    last = {}
    avoid = []
    for t,row in enumerate(top):
        last.update({db.sid[j]:t for j in row if j in hot})
        avoid.append([j for j in row if t>last.get(db.sid[j],-1000)+5])
    def exempt(predicate):
        return Strategy([[j for j in row if j not in hot or predicate(j)] for row in top])
    specs = dict(B=Strategy(top), low=Strategy(safe), rank=Strategy([row[:8] for row in top]),
                 trim=Strategy(top,lambda j:.05 if j in hot else .10),
                 abs45=exempt(lambda j:db.x[j,32]<=.045),
                 leader=exempt(lambda j:trend[j]), wait=Strategy(avoid))
    return specs,hot


def severe(trade,book):
    return trade.proceeds-trade.cost <= -.008*book.nav[trade.day-book.t0]


def details(book):
    v = book.trades
    cash = book.nav[0]
    loss = -np.array([r.pnl for r in v])
    big = [r for r in v if r.pnl<=-.08]
    return dict(**record(book),cuts=(loss[:,None]>=CUTS).sum(0),
                deep=len(big),risk=sum(severe(r,book) for r in v),
                dates=len({r.day for r in big}),deepCash=sum(r.cost-r.proceeds for r in big),
                deepWeight=sum((r.cost-r.proceeds)/book.nav[r.day-book.t0] for r in big)*100,
                cash=book.nav[-1]-cash,profit15=sum(r.pnl>=.14 for r in v),
                worstWeight=100*min(((r.proceeds-r.cost)/book.nav[r.day-book.t0] for r in v),default=0))


def attribute(db,b,p,hot):
    """Cash-flow identity in won. A new date for the same symbol is a new order."""
    base = {x.ix:x for x in b.trades}
    other = {x.ix:x for x in p.trades}
    assert len(base)==len(b.trades) and len(other)==len(p.trades)
    common = base.keys() & other.keys()
    for k in common:
        assert base[k].end==other[k].end and np.isclose(base[k].pnl,other[k].pnl,atol=1.e-9)
    cut = sorted(base.keys()-other.keys())
    add = sorted(other.keys()-base.keys())
    def flow(d,keys):
        return sum(d[k].proceeds-d[k].cost for k in keys)
    def info(d,keys):
        return [len(keys),sum(d[k].pnl<=-.08 for k in keys),sum(d[k].pnl>0 for k in keys),
                flow(d,keys),sum(d[k].reason=='target' for k in keys)]
    prev = [k for k in cut if k in hot]
    time = {}
    for k in other:
        time.setdefault(db.sid[k],[]).append(other[k].day)
    back = [k for k in prev if any(1 <= d-base[k].day <= 5 for d in time.get(db.sid[k],()))]
    resize = flow(other,common)-flow(base,common)
    delta = flow(other,add)-flow(base,cut)+resize
    assert abs(p.nav[-1]-b.nav[-1]-delta)<.1
    return dict(common=info(base,common),dropped=info(base,cut),added=info(other,add),
                droppedHot=info(base,prev),readmit=len(back),resized=resize,difference=delta)


def tail_stats(books,block,reps=5000):
    names = list(books)
    assert names[0]=='B'
    days = len(books['B'].series())
    # Entry cohorts stay together, including days with no entries.
    x = np.zeros((days,len(names),len(CUTS)+2))
    for i,r in enumerate(books.values()):
        for f in r.trades:
            x[f.day-r.t0,i] += np.r_[1.,-f.pnl>=CUTS,severe(f,r)]
    sums = x.sum(0)
    obs = 100*sums[:,1:]/np.maximum(sums[:,:1],1.)
    sim = circular_sum(x.reshape(days,-1),block,reps,709191+days+block).reshape(reps,len(names),-1)
    rate = 100*sim[:,:,1:]/np.maximum(sim[:,:,:1],1.)
    delta = obs[1:]-obs[:1]
    draws = rate[:,1:]-rate[:,:1]
    sd = draws.std(axis=0,ddof=1)
    margin = np.quantile((abs(draws-delta)/np.maximum(sd,1.e-9)).max((1,2)),.95)*sd
    for i,key in enumerate(names[1:]):
        yield dict(mode=key,difference=delta[i],lo=delta[i]-margin[i],hi=delta[i]+margin[i],
                   marginal=np.percentile(draws[:,i],[2.5,97.5],axis=0))


def shuffled(db,orders,hot,span,observed,pr,reps=160):
    """Negative control. Preserve per-year hot-pair rank and gate frequencies."""
    a,b = span
    active = np.array([t for t in range(a,b) if len(orders[t])])
    universe = np.array([orders[t] for t in active])
    count = np.isin(universe,list(hot))
    assert (count.sum(1)==2).all()
    years = db.year[active]
    idx = [np.flatnonzero(years==year) for year in np.unique(years)]
    rng = np.random.default_rng(511239+a)
    values = []
    def pick(r):
        m = r.metrics()
        return [m['cagr'],m['dd'],100*np.mean([u.pnl<=-.08 for u in r.trades]),
                100*np.mean([severe(u,r) for u in r.trades])]
    for _ in range(reps):
        block = count.copy()
        for ids in idx:
            block[ids] = count[rng.permutation(ids)]
        row = [[] for _ in orders]
        chosen = universe[~block].reshape(len(active),8)
        for t,s in zip(active,chosen):
            row[t] = s.tolist()
        values.append(pick(replay(db,Strategy(row),span,TESTS['strict'])))
    obs = np.asarray(pick(observed))
    v = np.array(values)
    tail = ((v-obs)*np.array([1,1,-1,-1])>=0.).sum(0)
    emit('ldPlacebo',period=pr,reps=reps,low=obs,bounds=np.percentile(v,[5,50,95],axis=0),
         asGood=tail)


def study(db):
    top = prepare(db)
    tr = leadership(db)
    spec,hot = alternatives(db,top,tr.trend)
    periods = {**PERIODS, 'long':(2016,2026), **YEARS}
    for pr,years in periods.items():
        span = db.span(*years)
        for test,opts in STRESS.items():
            if test!='strict' and pr not in ('test','dev','whole'):
                continue
            books = {}
            for key,s in spec.items():
                r = replay(db,s,span,opts)
                reconcile(db,r,opts)
                books[key] = r
                emit('ldRisk',period=pr,case=test,mode=key,**details(r),
                     month=monthly(db,r) if test=='strict' and pr in ('test','whole') else [])
                if key!='B' and test=='strict':
                    emit('ldAttribution',period=pr,mode=key,**attribute(db,books['B'],r,hot))
            if test=='strict' and not pr.isdigit():
                logs = np.column_stack([np.log1p(r.series()) for r in books.values()])
                pairs = [(k,'B') for k in books if k!='B']+[(k,'low') for k in books if k not in ('B','low')]
                for block in (20,60):
                    for r in effects(logs, books['B'].length,list(books),pairs,block,5000):
                        emit('ldGrowthCI',period=pr,block=block,**r)
                    for r in tail_stats(books,block):
                        emit('ldTailCI',period=pr,block=block,**r)
                if pr in ('test','whole'):
                    shuffled(db,top,hot,span,books['low'],pr)
