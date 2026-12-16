"""Matched opportunity sets, rolling starts and end-of-window sensitivity."""
import numpy as np
from ..evaluate import emit
from ..shortlist import prepare
from ..four_windows import windows,stats
from ..rebuild.validation import monthly
from .atr import plans
from .book import instructions,simulate
from .walk import walk
from .report import masks


def day_bank(db,e,selected):
    all_days = [[] for _ in range(db.days)]
    for j,t in enumerate(e.t):
        all_days[t].append(j)
    return [(d,row,len(selected[d])) for d,row in enumerate(all_days) if selected[d]]


def shuffled(bank,length,rng):
    orders = [[] for _ in range(length)]
    for d,row,count in bank:
        orders[d] = rng.choice(row,count,replace=False).tolist()
    return orders


def accounts(db,r,rows,span,cut=False):
    output = {}
    for name,(top,picks,kind) in rows.items():
        if cut:
            # Announced study-end cutoff, no partially observed entries.
            top = [x if t+20<=span[1] else [] for t,x in enumerate(top)]
            picks = [x if t+10<=span[1] else [] for t,x in enumerate(picks)]
        book,_ = simulate(db,span,top,r.e,picks,kind,checks=r.out)
        if cut:
            assert not any(x.reason=='end' for x in book.trades)
        output[name] = book
    return output


def vector(book):
    v = book.nav
    return [100*(v[-1]/v[0]-1),100*(v/np.maximum.accumulate(v)-1).min(),
            len(book.trades),100*book.exposure.mean()]


def study(db):
    r = walk(db,controls=False)
    top = prepare(db)
    low = plans(db,top)['low'].orders
    selected = instructions(db,r.e,masks(db,r)['q90'],r.raw['joint'][:,0])
    rows = dict(B=(top,selected,'B'),low=(low,selected,'B'),dip=(top,selected,'dip'),
                fill=(top,selected,'last'),lowfill=(low,selected,'last'))
    bank = day_bank(db,r.e,selected)
    for period,year in [('whole',2019),('test',2024)]:
        span = db.span(year,2026)
        ref = accounts(db,r,rows,span)
        for cut,books in [(False,ref),(True,accounts(db,r,rows,span,True))]:
            for key,book in books.items():
                emit('pbEnd',period=period,mode=key,cut=int(cut),**book.metrics(),
                     month=monthly(db,book) if not cut else [])
        rng = np.random.default_rng(70071)
        population = []
        for _ in range(160):
            # Randomization is on nominations, before any fill decisions.
            bets = shuffled(bank,db.days,rng)
            result,_ = simulate(db,span,top,r.e,bets,'dip',checks=r.out)
            pop = result.metrics()
            population.append([pop['cagr'],pop['dd'],pop['avg'],pop['win']])
        values = np.asarray(population)
        obs = ref['dip'].metrics()
        actual = np.array([obs['cagr'],obs['dd'],obs['avg'],obs['win']])
        emit('pbNull',period=period,n=len(values),actual=actual,
             q=np.percentile(values,[5,50,95],axis=0),above=(values>=actual).sum(0))
    for months in (12,24):
        spans = windows(db.dates,months)
        v = {k:[] for k in rows}
        for span in spans:
            for key,book in accounts(db,r,rows,span).items():
                v[key].append(vector(book))
        for period,year in [('whole',2019),('test',2024)]:
            ii = np.array([db.year[a]>=year for a,b in spans])
            for key in rows:
                values = np.asarray(v[key])[ii]
                control = np.asarray(v['B'])[ii]
                emit('pbRoll',period=period,months=months,mode=key,**stats(values,control))
