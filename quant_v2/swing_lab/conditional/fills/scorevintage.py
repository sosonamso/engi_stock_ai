"""Earlier-market and score-map sensitivity. No claims of historical display."""
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..features import features
from ..ledger import metrics
from .execution import plan
from .hold_points import dashboard,calibrate,lookup,historical
from .liquid_scores import flagset,offer
from .liquid_credit import summary
from .scoreguard import book
from .contest import bands

REPS=4000
INTERVALS={'early':(2019,2021),'main':(2022,2026),'all':(2019,2026),
           'prior':(2019,2025),'pre20':(2019,2020),'recent':(2024,2026)}
INTERVALS.update({str(i):(i,i) for i in range(2019,2027)})
VINTAGES=('grow','fixed','rolling','quarter','skip20','replica')


def bounds(mode,year,quarter):
    """Year floor for signals, strict deadline for maturity, then the evaluation window."""
    if mode not in VINTAGES or quarter not in (1,4,7,10):raise ValueError('version')
    start=f'{year}{quarter:02d}01'
    end=f'{year+1}0101' if mode!='quarter' or quarter==10 else f'{year}{quarter+3:02d}01'
    if mode!='quarter' and quarter!=1:raise ValueError('month')
    earliest=year-3 if mode=='rolling' else 2019 if mode=='replica' and year>=2022 else 2016
    cutoff='20190101' if mode=='fixed' else start
    return f'{earliest}0101',cutoff,start,end


def version(db,mon,archive,mode):
    p=np.full(db.n,-1,np.int16)
    history=set()
    dates=np.asarray(db.dates)
    for yr in range(2019,2027):
        for month in ((1,4,7,10) if mode=='quarter' else (1,)):
            floor,cut,start,end=bounds(mode,yr,month)
            rows=[r for r in archive if r[0]>=floor and r[1]<cut and (mode!='skip20' or r[0][:4]!='2020')]
            table,stats=calibrate(rows,cut)
            assert stats['last']<cut<=start
            points,_=lookup(table)
            test=np.flatnonzero((dates>=start)&(dates<end))
            if not len(test):continue
            assert not history.intersection(test)
            history.update(test)
            for t in test:
                sl=db.sl(t)
                p[sl]=points[mon.regime[t],np.searchsorted(table['edges'],db.base[sl])]
            obs=slice(db.ptr[test.min()],db.ptr[test.max()+1])
            if mode=='replica' and yr>=2022:np.testing.assert_equal(mon.points[obs],p[obs])
            emit('rsMapBuild',mode=mode,year=yr,month=month,oldest=stats['first'],newest=stats['last'],
                 first=dates[test.min()],days=len(test),train=stats['n'],valid=stats['valid'],
                 test=len(p[obs]),covered=(p[obs]>=0).sum(),above=(p[obs]>=90).sum())
    assert history==set(np.flatnonzero((db.year>=2019)&(db.year<=2026)))
    return p


def references(db,mon):
    archive=[(db.dates[t],db.dates[t+20],int(mon.regime[t]),db.base[db.sl(t)],historical(db,t))
             for t in range(db.days-20) if db.year[t]>=2016 and db.year[t+20]<=2026]
    return {v:version(db,mon,archive,v) for v in VINTAGES}


def names(z,maps):
    off=~z.db.allowed[z.t]
    ok=off&z.f.only[z.i]
    rank=z.mon.rank[z.i]
    rows=np.diff(z.db.ptr)[z.t]
    flags={'base':np.zeros(len(ok),bool)}
    flags.update({k:ok&(v[z.i]>=90) for k,v in maps.items()})
    flags.update(rank10=ok&(rank<=10),top5=ok&(rank<=np.ceil(.05*rows)),liquid=ok)
    assert np.array_equal(flags['replica'],z.liquid)
    return flags


def describe(z,p,w,flag,ref):
    inside=(z.t>=w[0])&(z.t<w[1])
    use=inside&flag
    joint=inside&ref
    union=use|joint
    overlap=joint&use
    return dict(eligible=use.sum(),dates=len(np.unique(z.t[use])),
            extra=(use&~z.orig).sum(),same=overlap.sum(),joined=union.sum())


def evaluate(z,b,tag,flags):
    db=z.db
    compare={p:{} for p in INTERVALS}
    for name,flag in flags.items():
        if tag=='hard' and name not in ('base','replica','grow','rolling','rank10'):continue
        q=offer(z,tag=tag,supplement=flag)
        for p,years in INTERVALS.items():
            if p.isdigit() and tag=='hard':continue
            span=db.span(*years)
            ref=flags['replica']
            a=describe(z,p,span,flag,ref)
            r=book(z,b,q,span)
            m=metrics(db,r)
            additions=[s for s in r.trades if s.ix in q.alt]
            y=np.array([v.pnl*100 for v in additions])
            extra=summary(y)
            if len(y)>=10:
                extra.update(profit=sum(v.proceeds-v.cost for v in additions)*100/r.nav[0],
                             days=len(set(v.day for v in additions)))
            emit('rsMapBook',group=tag,period=p,mode=name,availability=a,extra=extra,
                **{k:m[k] for k in ('n','offered','total','cagr','dd','win','avg','pf','exposure','tail') if k in m})
            if not p.isdigit():compare[p][name]=r
    for p,books in compare.items():
        if not books or p not in ('early','main','all','prior'):continue
        matrix=np.column_stack([np.log1p(q.series()) for q in books.values()])
        keys=list(books)
        pairs=[(i,'base') for i in keys if i!='base']
        pairs.extend([('replica',k) for k in keys if k not in ('replica','base')])
        for metric,row in bands(matrix,keys,pairs,books['base'].length,60,REPS):
            emit('rsMapCI',group=tag,period=p,metric=metric,**row)


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    f=features(db)
    maps=references(db,mon)
    z=flagset(db,mon,f,first=2019,points=maps['replica'])
    flags=names(z,maps)
    for tag in ('regular','hard'):
        b=plan(db,top,tag).opening
        evaluate(z,b,tag,flags)
