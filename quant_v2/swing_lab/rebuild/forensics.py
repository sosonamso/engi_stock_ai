"""Descriptive attribution of the frozen accounts. No altered order or parameter.

The split by B permission and the months of May to July 2026 are post hoc.
Calculate daily contributions from the original realized and mark-to-market
cash flows. Never drop, re-size, re-rank, re-time or replace an actual fill.
"""
import numpy as np
from ..evaluate import emit
from .settlement import liquidation
from .book import replay,TESTS
from .frozen import marks,portfolios,confirm,eligibility

CATEGORIES=('weakNoB','weakB','strong','other')
CLOCK=('first','secondThird','fourFive','sixTen','later')
INTERVALS={'dev':(2016,2023),'whole':(2016,2026),'main':(2022,2026),
           'test':(2024,2026),'2024':(2024,2024),'2025':(2025,2025),'2026':(2026,2026)}


def reconcile_parts(db,st,r,mode,test):
    """Each mark is end-of-day market value until sale. Last cash is net."""
    weak,broad=eligibility(st)
    group=np.where(weak,db.allowed.astype(int),np.where(broad,2,3))
    days=len(r.nav)-1
    split=np.zeros((days,len(CATEGORIES)))
    age=np.zeros((days,len(CLOCK)))
    open_gap=np.zeros(days)
    invested=np.zeros((days,len(CATEGORIES)))
    evidence=[[] for _ in CATEGORIES]
    for tr in r.trades:
        s=db.t[tr.ix]
        begin=tr.day-r.t0
        k=group[s]
        clock=10 if mode=='HP' and weak[s] else None
        cost,received,marks=liquidation(db,tr,r.last,clock,TESTS[test].costs)
        n=len(marks)+1
        delta=np.diff(np.r_[cost,marks,received])
        split[begin:begin+n,k]+=delta
        invested[begin:begin+n,k]+=np.r_[cost,marks]
        for step,value in enumerate(delta):
            bucket=0 if step==0 else 1 if step<3 else 2 if step<5 else 3 if step<10 else 4
            age[begin+step,bucket]+=value
        # Overnight part of a next-open stop or a scheduled rotation. Includes exit costs.
        if tr.reason in ('stop','rotate','reduce'):
            open_gap[begin+n-1]+=delta[-1]
        evidence[k].append([tr.pnl*100,tr.day,tr.reason=='target',tr.reason=='stop',n,db.stops[tr.ix]])
    for matrix in (age,split):
        np.testing.assert_allclose(matrix.sum(1),np.diff(r.nav),atol=.001,rtol=0)
    np.testing.assert_allclose(invested.sum(1)/r.nav[:-1],r.exposure,atol=.000001)
    groups={}
    for name,rows in zip(CATEGORIES,evidence):
        if not rows:continue
        a=np.array(rows)
        groups[name]=dict(n=len(a),days=len(np.unique(a[:,1])),win=100*(a[:,0]>0).mean(),
                          avg=a[:,0].mean(),target=a[:,2].sum(),stop=a[:,3].sum(),
                          life=a[:,4].mean(),risk=100*a[:,5].mean())
    return split,age,invested,open_gap,groups


def worst_span(nav):
    trough=int(np.argmin(nav/np.maximum.accumulate(nav)))
    peak=int(np.argmax(nav[:trough+1]))
    return peak,trough


def decompose(db,st,r,mode,period,test):
    split,age,invested,gaps,group=reconcile_parts(db,st,r,mode,test)
    dates=db.dates[r.t0:r.last+1]
    low,high=worst_span(r.nav)
    ranges={'all':(0,len(dates))}
    if high>low:ranges['drawdown']=(low,high)
    if period in ('test','2026'):
        spans={str(y):(str(y)+'01',str(y)+'12') for y in [2024,2025,2026]}
        spans.update({'shock':('202605','202607'),'jul':('202607','202607'),
                      'aug':('202608','202608')})
        for key,(start,end) in spans.items():
            ix=[i for i,v in enumerate(dates) if start<=v[:6]<=end]
            if ix:ranges[key]=(ix[0],ix[-1]+1)
    summary={}
    for tag,(a,b) in ranges.items():
        scalar=100/r.nav[a]
        byState=split[a:b].sum(0)*scalar
        byAge=age[a:b].sum(0)*scalar
        busy=invested[a:b]/r.nav[a:b,None]
        y=100*(r.nav[b]/r.nav[a]-1)
        np.testing.assert_allclose([byState.sum(),byAge.sum()],[y,y],atol=.0001)
        summary[tag]=dict(before=dates[a-1] if a else 'initial',first=dates[a],last=dates[b-1],
                         sessions=b-a,total=y,state=byState,age=byAge,gap=gaps[a:b].sum()*scalar,
                         exposure=100*busy.mean(0),emptyDays=(busy.sum(1)<1e-9).sum(),
                         activeDays=(busy.sum(1)>1.e-9).sum())
    emit('xParts',mode=mode,test=test,period=period,n=len(r.trades),cagr=r.metrics()['cagr'],
         dd=r.metrics()['dd'],states=CATEGORIES,ages=CLOCK,groups=group,spans=summary)


def study(db):
    from .paper import verify_files
    verify_files()
    assert db.dates[-1]=='20261214'
    st,ls,books=portfolios(db,marks(db,full=False),full=False)
    confirm(db,books)
    for label,years in INTERVALS.items():
        for test in ['std','strict']:
            for key,spec in books.items():
                result=replay(db,spec,db.span(*years),TESTS[test])
                decompose(db,st,result,key,label,test)
