"""How much of NU survives broader selection and a fixed prior-year choice?"""
import io
from collections import Counter
from contextlib import redirect_stdout
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ...shortlist import prepare
from ..statistics import period
from .bridge_labels import CUBE,UNLIMITED,BOOKS,archive
from .fitrules import fit
from .execution import plan
from .hold_trials import tables
from .learn_compare import ERAS,STAT
from .learn_outcomes import ENTRIES,sources,outcomes
from .rulecheck import SIZES,book
from .nu_error import adjusted,Family,datesum

VOTERS=CUBE+UNLIMITED
NAMES=BOOKS+('vote',)
WALK=('B','NU','vote','past')
INTERVALS=(60,20,120)


def vote(rows,volume):
    if any(len(r)!=10 or len(set(r))!=10 for r in rows):raise ValueError('lists')
    scores=Counter()
    for row in rows:
        for j,v in enumerate(row):scores[int(v)]+=10-j
    if len(scores)<10:raise ValueError('vote')
    return sorted(scores,key=lambda v:(-scores[v],-volume[v],v))[:10]


def panel(db):
    top=prepare(db)
    # Same unmodified fit; its separate detailed reports live in the prior study.
    with redirect_stdout(io.StringIO()):series=fit(db,top,archive(db))
    series['vote']=[vote([series[k][t]for k in VOTERS],db.x[:,44])if row else []for t,row in enumerate(top)]
    if tuple(series)!=NAMES:raise ValueError('model order')
    return series


def all_tickets(db,seq):
    """Return (10 tickets x signal date) without disallowing a future lock."""
    ix=np.asarray([v for row in seq for v in row],dtype=int)
    ix=ix[db.t[ix]+HOLD<db.days]
    t=db.t[ix].reshape(-1,10)
    assert (t==t[:,[0]]).all() and (np.diff(t[:,0])>0).all()
    t=t[:,0]
    y={}
    for e,s in sources(db,ix).items():
        q=outcomes(db,s,e=='touch')
        x=100*q.net.reshape(-1,10)
        z=q.fill.reshape(-1,10)
        assert (x[~z]==0.).all()
        y[e]=x,z
    return t,ix.reshape(-1,10),y


def concentration(db,t,s0,s1,a,b,meta):
    # a and b are ticket scores in %, misses as cash, no missing values.
    x=np.column_stack([-a,b])/a.size
    daily=x.sum(1)
    sym=db.sid[np.column_stack([s0,s1])]
    for kind,values,keys in (('issue',x.ravel(),sym.ravel()),('signal',daily,t),
                              ('year',daily,db.year[t])):
        if len(np.unique(keys))<10:continue
        record=datesum(values,keys)
        assert abs(record['total']-b.mean()+a.mean())<1.e-8
        emit('rsFamilyDelete',**meta,unit=kind,**record)
    if meta['period']=='all':
        # Years are by signal date. Labels from December may end the next year.
        for year in np.unique(db.year[t]):
            use=db.year[t]==year
            if use.sum()>=10:
                emit('rsFamilyYear',entry=meta['entry'],year=year,days=use.sum(),base=a[use].mean(),
                    other=b[use].mean(),diff=b[use].mean()-a[use].mean(),
                    amount=daily[use].sum(),better=(daily[use]>1.e-10).sum())


def ticket_summary(db,bank,p,span):
    a,b=span
    t=bank['B'][0]
    assert all(np.array_equal(v[0],t)for v in bank.values())
    j=np.flatnonzero((t>=a)&(t+HOLD<=b))
    use=t[j]
    spaces=[]
    for e in ENTRIES:
        masks=np.array([np.isfinite(v[2][e][0][j]).all(1)for v in bank.values()])
        common=masks.all(axis=0)
        if common.sum()<10:raise ValueError('matching')
        m=use[common]
        live=np.zeros(b-HOLD+1-a)
        live[m-a]=1.
        scores=np.zeros((len(live),len(bank)))
        meta=dict(period=p,entry=e)
        for u,(k,(_,ids,terms))in enumerate(bank.items()):
            x,z=terms[e]
            v=x[j]
            known=np.isfinite(v)
            q=v[common]
            scores[m-a,u]=q.mean(1)
            emit('rsFamilyOffer',**meta,mode=k,dates=len(v),n=v.size,fills=z[j].sum(),
                matched=len(m),missed=(~known).sum(),equal=q.mean(),fillWin=(q>0).sum()*100/z[j][common].sum(),
                zero=np.nan_to_num(v).mean(),lost=np.nan_to_num(v,nan=-100.).mean())
        s0,s1=[bank[k][1][j][common]for k in ('B','NU')]
        base,new=[bank[k][2][e][0][j][common]for k in ('B','NU')]
        concentration(db,m,s0,s1,base,new,meta)
        spaces.append(Family(scores,meta,tuple(bank),dates=live))
    return spaces


def choices(years,nav,first=2019):
    """For every new signal year take the winner only as of the last prior close."""
    years=np.asarray(years)
    if not len(years) or np.any(np.diff(years)<0):raise ValueError('calendar')
    n=len(years)
    if list(nav)[0]!='B' or any(len(v)!=n for v in nav.values()):raise ValueError('baseline')
    result={}
    for yr in range(first,int(years[-1])+1):
        i=np.searchsorted(years,yr)-1
        if i<0 or years[i]!=yr-1 or years[i+1]!=yr:raise ValueError('prior year')
        values={k:v[i]for k,v in nav.items()}
        if min(values.values())<=0 or not np.isfinite(list(values.values())).all():raise ValueError('account')
        result[yr]=(max(values,key=values.get),i)
    return result


def switched(db,series,books,span,meta):
    a,b=span
    nav={k:books[k].nav[1:]for k in ('B',*VOTERS)}
    years=db.year[a:b+1]
    decisions=choices(years,nav)
    selected=[]
    for year,(k,index)in decisions.items():
        t=a+index
        assert int(db.year[t])<year and db.year[t+1]==year
        emit('rsFamilyPick',**meta,year=year,cut=db.dates[t],first=db.dates[t+1],winner=k,
             b=100*(nav['B'][index]/books['B'].nav[0]-1),
             best=100*(nav[k][index]/books['B'].nav[0]-1))
    for t in range(db.days):
        y=int(db.year[t])
        k=decisions[y][0]if y in decisions else 'B'
        selected.append(series[k][t])
    return tables(plan(db,selected,'regular'))[meta['entry']]


def ledger(db,specs,keys,span,meta):
    r={}
    for k in keys:
        v=book(db,specs[k],span,meta['minute'],size=meta['size'])
        r[k]=v
        z=v.metrics()
        assert v.checks['maxSlots']<=10 and z['n']>=10
        emit('rsFamilyCash',mode=k,**meta,**{w:z[w]for w in STAT})
    x=np.column_stack([np.diff(np.log(v.nav[1:]))for v in r.values()])
    family=Family(x,meta,tuple(keys),years=r['B'].length)
    np.testing.assert_allclose(100*np.expm1(x.sum(0)/family.years),[v.metrics()['cagr']for v in r.values()],
                               atol=1.e-7,rtol=0)
    return family,r


def audit(groups,metric):
    for block in INTERVALS:
        for v in adjusted(groups,block):
            # Store all at 60, robustness for focal alternatives only.
            if block==60 or v['mode']in ('NU','vote','past'):
                emit('rsFamilyCI',metric=metric,**v)


def study(db):
    seq=panel(db)
    periods={p:period(db,ERAS[p])for p in ('all','hist','since19')}
    bank={k:all_tickets(db,q)for k,q in seq.items()}
    for p,span in periods.items():audit(ticket_summary(db,bank,p,span),'ev')
    spec={k:tables(plan(db,q,'regular'))for k,q in seq.items()}
    groups={p:[]for p in periods}
    for e in ENTRIES:
        for m in (0,5):
            for size in SIZES:
                specs={k:s[e]for k,s in spec.items()}
                meta=dict(entry=e,minute=m,size=size)
                for p,span in periods.items():
                    family,books=ledger(db,specs,WALK if p=='since19'else NAMES,span,dict(**meta,period=p))
                    groups[p].append(family)
                    if p=='all':
                        specs['past']=switched(db,seq,books,span,meta)
    for p,items in groups.items():audit(items,'cagr')
