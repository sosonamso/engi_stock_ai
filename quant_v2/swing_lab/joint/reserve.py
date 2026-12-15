"""Two pre-reserved slots, no liquidation of holdings when the gate goes off."""
from dataclasses import dataclass
from datetime import date
import math
import numpy as np

from ..account import BASE, Result
from ..data import SEG, O, C, RAW, FEE, HOLD
from ..evaluate import emit
from ..four_windows import stats, windows
from ..head_to_head import FRESH
from ..network import SEEDS
from ..rebuild.book import Holding, Strategy, TESTS, replay, record
from ..rebuild.settlement import reconcile
from ..shortlist import make_tables, prepare
from ..stages import low_atr
from ..universe import train_universe
from .accounts import effects, FIELDS

CORE = {'main':(2022,2026),'all':(2016,2026),'late':(2024,2026)}
PERIODS = {**CORE,'pre':(2022,2025),'early':(2019,2021),'old':(2016,2018)}
CONTRASTS = [('reserve','B'), ('reserve','switch'), ('reserve','cap8'),
             ('reserve','seats'), ('seats','B'), ('switch','B'), ('cap8','B')]


@dataclass
class Plan:
    rows: list
    slots: np.ndarray


def recipes(top, low, both):
    """Cap absolute occupancy at order time. Never force an existing sale."""
    if not len(top)==len(low)==len(both):
        raise ValueError('length')
    if any(q and not b for b,q in zip(top,both)):
        raise ValueError('B veto')
    switched = [x if on else y for on,x,y in zip(both,low,top)]
    full = np.full(len(both),10)
    seats = np.where(both,10,8)
    return dict(B=Plan(top,full), cap8=Plan(top,full-2), switch=Plan(switched,full),
                seats=Plan(top,seats), reserve=Plan(switched,seats))


def replay_cap(db, plan, span, test):
    """Original ten-slot cash budget. The day limit constrains NEW orders only."""
    first, last = span
    ex = TESTS[test]
    assert not ex.close
    fees = ex.costs
    cash = 1.e8
    nav, exposure = [cash], []
    lots, trades = {}, []
    offered = 0
    for t in range(first,last+1):
        s = t-fees.lag
        if s>=first and len(lots)<plan.slots[s] and (not ex.mature or t+HOLD-1<=last):
            remaining = plan.slots[s]-len(lots)
            available = cash/(10-len(lots))
            for j in plan.rows[s]:
                if remaining==0:
                    break
                k = db.sid[j]
                assert db.t[j]==s and 0<=plan.slots[s]<=10
                if k in lots:
                    continue
                anchor = db.tape[db.lut[s,k]]
                size = min(.10*nav[-1],available,cash)
                if ex.participation:
                    size = min(size,math.expm1(db.x[j,44])*ex.participation)
                if ex.ceiling:
                    ceiling = anchor[C]*(1+ex.ceiling)
                    raw = ceiling*anchor[RAW]/anchor[O]
                    qty = math.floor(size/(raw*(1+fees.slip)*(1+FEE)))
                    if qty<1:
                        continue
                    remaining -= 1
                    offered += 1
                px = db.tape[db.lut[t,k]]
                prior = db.tape[db.lut[t-1,k]]
                if (not px[SEG] or px[SEG]!=anchor[SEG] or px[SEG]!=prior[SEG]
                        or not 0<px[O]<=1.28*prior[C]):
                    continue
                if ex.ceiling:
                    if (not math.isclose(px[RAW]/px[O],anchor[RAW]/anchor[O],rel_tol=1.e-6)
                            or px[O]>ceiling or px[RAW]>raw or px[O]>=1.28*prior[C]):
                        continue
                else:
                    offered += 1
                    qty = math.floor(size/(px[RAW]*(1+fees.slip)*(1+FEE)))
                    if qty<1:
                        continue
                    remaining -= 1
                lot = Holding(db,j,t,px,qty,BASE,fees)
                lot.reassess = None
                assert lot.cost<=size+.01
                cash -= lot.cost
                lots[k] = lot
        assert cash>=-.01 and len(lots)<=10
        exposure.append(1-cash/nav[-1])
        for k,lot in list(lots.items()):
            done = lot.update(t,t==last)
            if done:
                trades.append(done)
                del lots[k]
                cash += done.proceeds
            else:
                assert not lot.proceeds
        nav.append(cash+sum(l.raw*l.left*l.mark for l in lots.values()))
    assert not lots
    assert abs(nav[-1]-nav[0]-sum(x.proceeds-x.cost for x in trades))<.1
    length = (date.fromisoformat(db.dates[last])-date.fromisoformat(db.dates[first])).days/365.25
    return Result(np.array(nav),np.array(exposure),trades,first,last,length,offered)


def no_recent(mask):
    """Look back at the full history, even when the portfolio starts later."""
    ix = np.flatnonzero(mask)
    out = np.zeros(len(mask),bool)
    if len(ix):
        out[ix[np.r_[True,np.diff(ix)>HOLD]]] = True
    return out


def occupancy(db,r,plan,low,both):
    """Only pre-open inventory may block a purchase, including pending sales."""
    active = [set() for _ in range(r.last-r.t0+1)]
    bought = [set() for _ in active]
    for tr in r.trades:
        day, end = tr.day-r.t0,tr.end-r.t0
        k = db.sid[tr.ix]
        bought[day].add(k)
        for s in range(day,end):
            active[s].add(k)
    first = no_recent(both)
    values = []
    for t in range(r.t0,r.last):
        held = active[t-r.t0]
        entered = bought[t-r.t0+1]
        if len(entered)>max(0,plan.slots[t]-len(held)) or held&entered:
            raise ValueError('occupancy')
        if both[t]:
            watch = set(db.sid[low[t]])
            assert len(watch)==8
            values.append([first[t],len(held),len(watch&held),len(entered),len(entered&watch)])
    if not values:
        return {}
    x = np.array(values,int)
    out = {}
    for k, rows in [('all',x),('new',x[x[:,0]==1]),('repeat',x[x[:,0]==0])]:
        if len(rows):
            _,held,overlap,new,focused = rows.T
            out[k] = dict(n=len(rows),full=(held==10).sum(),held=held.mean(),
                 already=overlap.mean(),covered=(overlap>0).sum(),active=(new>0).sum(),
                 count=new.sum(),newLow=focused.sum(),enteredLow=(focused>0).sum(),
                 coveredAfter=((overlap+focused)>0).sum(),emptyFull=((held==10)&(overlap==0)).sum())
    return out


def accounts(db, plans, low, both, fresh):
    for w,yrs in PERIODS.items():
        span = db.span(*yrs)
        cases = ('std','strict','lag','cost','hard','mature') if w in CORE else ('std','strict')
        for test in cases:
            results = {}
            for k,p in plans.items():
                r = replay_cap(db,p,span,test)
                results[k] = r
                summary = record(r)
                info = {field:summary[field] for field in FIELDS}
                verify = reconcile(db,r,TESTS[test])
                if k in ('B','switch'):
                    ref = replay(db,Strategy(p.rows),span,TESTS[test])
                    np.testing.assert_allclose(r.nav,ref.nav,rtol=0,atol=.0001)
                    assert [(u.ix,u.day,u.end,u.qty) for u in r.trades]==[
                           (u.ix,u.day,u.end,u.qty) for u in ref.trades]
                if test in ('std','strict'):
                    info['signals'] = occupancy(db,r,p,low,both)
                    if w=='main':
                        assert info['signals']['all']['n']==(93 if fresh else 92)
                emit('sAccount',mode=k,period=w,test=test,gap=verify['gap'],**info)
            if w in CORE and test in ('std','strict'):
                x = np.column_stack([np.log1p(r.series()) for r in results.values()])
                for block in (20,60,120):
                    for row in effects(x,results['B'].length,list(results),CONTRASTS,block):
                        emit('sPair',period=w,test=test,block=block,**row)
    print('SEAT_ACCOUNTS_OK',flush=True)


def starts(db, plans):
    ranges = windows(db.dates,12,first='201601')
    start = np.array([db.year[x] for x,y in ranges])
    for test in ('std','strict'):
        values = {}
        for k, plan in plans.items():
            runs = []
            for span in ranges:
                r = replay_cap(db,plan,span,test)
                nav = r.nav
                runs.append([100*(nav[-1]/nav[0]-1),100*(nav/np.maximum.accumulate(nav)-1).min(),
                             len(r.trades),100*r.exposure.mean()])
            values[k] = np.array(runs)
        for w,(y,_) in CORE.items():
            keep = start>=y
            for k in plans:
                emit('sRoll',period=w,mode=k,test=test,**stats(values[k][keep],values['B'][keep]))
    print('SEAT_RESTARTS_OK',flush=True)


def controls(db, top, low, both, reps=250):
    active = np.flatnonzero([bool(row) for row in top[:-1]])
    groups = [active[db.year[active]==y] for y in np.unique(db.year[active])]
    rng = np.random.default_rng(6201650)
    fields = ['cagr','dd','exposure','n','win','avg']
    # Same rolls for the two ways of sizing orders and the two spans.
    data = {(w,test):[] for w in ('main','all') for test in ('std','strict')}
    for trial in range(reps+1):
        shifted = both.copy()
        if trial:
            for g in groups:
                shifted[g] = np.roll(both[g],rng.integers(len(g)))
        plan = recipes(top,low,shifted)['reserve']
        for (w,test),bank in data.items():
            r = replay_cap(db,plan,db.span(*CORE[w]),test)
            m = r.metrics()
            bank.append([m[f] for f in fields])
    for (w,test),bank in data.items():
        obs, sample = np.asarray(bank[0]),np.asarray(bank[1:])
        assert np.isfinite(sample).all()
        emit('sNull',period=w,test=test,n=reps,fields=fields,actual=obs,
             dist=np.percentile(sample,[2.5,50,97.5],axis=0),above=(sample>=obs).sum(0))
    print('SEAT_CONTROLS_OK',flush=True)


def study(db, fresh):
    assert db.dates[-1]=='20261214' and db.n==2212879
    top = prepare(db)
    low = low_atr(db,top)
    table,daily = make_tables(db,top)
    both = np.array([bool(a) for a in top])
    for name in ('mlp','lstm'):
        p,_,_ = train_universe(db,table,name,None,'market',first=2016,initial=FRESH if fresh else SEEDS)
        assert np.isfinite(p).all()
        both[daily.t] &= p.reshape(-1,10).max(1)>=.60
    plans = recipes(top,low,both)
    accounts(db,plans,low,both,fresh)
    starts(db,plans)
    controls(db,top,low,both)
    print('SEAT_FINISHED','fresh' if fresh else 'reference',flush=True)
