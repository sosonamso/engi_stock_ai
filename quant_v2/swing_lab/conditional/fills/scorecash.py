"""Recompute the entire account after admitting extra score signals.
No change to either the live B order list or the R2 entry threshold.
"""
from dataclasses import replace
from collections import Counter
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..features import features
from ..combination import recovery
from ..ledger import simulate,metrics
from .hold_points import dashboard
from .execution import plan
from .contest import bands
from .score_admit import MAIN,CORE,STRESS,CHECKS,flags,queued

REPS=4000
CONDITIONS={'standard':{},'thin':dict(participation=.001),
            'small':dict(capital=1.e7),'large':dict(capital=5.e8)}


def contributions(r,journal,alt,primary,db,more=False):
    keys=('B','R2','new')
    def side(i):
        if i in primary:return 'R2'
        if i in alt:return 'new'
        return 'B'
    counts=Counter(side(q[1]) for q in journal)
    assert len(journal)==r.offered
    placed=[q[1] for q in journal if q[0]=='extra']
    if placed:
        days=db.t[placed]
        assert not db.allowed[days].any() and np.bincount(days).max()<=2
        assert all((j in alt)^(j in primary) for j in placed)
    actual={k:[t for t in r.trades if side(t.ix)==k] for k in keys}
    out={}
    pnl=0.
    for k,cols in actual.items():
        cash=sum(t.proceeds-t.cost for t in cols)
        pnl+=cash
        n=len(cols)
        v=dict(n=n,orders=counts[k],dates=len(set(t.day for t in cols)))
        if n>=10:
            y=np.array([t.pnl*100 for t in cols])
            v.update(profit=cash*100/r.nav[0],capital=100*sum(t.cost for t in cols)/r.nav[0],
                ev=y.mean(),win=100*(y>0).mean(),below=(y<=-5).sum(),above=(y>=8).sum(),
                stops=sum(t.reason=='stop' for t in cols),ma5=sum(t.reason=='recovery' for t in cols))
            if more:
                v.update(days=np.mean([t.end-t.day+1 for t in cols]),deep=(y<=-8).sum(),
                  median=np.median(y),gain=y[y>0].mean() if (y>0).any() else None,
                  loss=y[y<=0].mean() if (y<=0).any() else None)
        out[k]=v
    assert abs((r.nav[-1]-r.nav[0])-pnl)<.1
    return out


def simulation(z,b,mode,tag,span,**kw):
    extra,alt,primary=queued(z,mode,tag)
    sources=([b] if mode not in ('alone','R2') else [])+([extra] if mode!='B' else [])
    journal=[]
    r=simulate(z.db,sources,span,journal=journal,**kw)
    assert r.checks['unresolved']==0
    result=contributions(r,journal,alt,primary,z.db,True)
    a,last=span
    if len(alt):
        reachable=np.fromiter(alt,dtype=int)
        t=z.db.t[reachable]
        take=(t>=a)&(t<last)
        result['new'].update(eligible=take.sum(),sessions=len(np.unique(t[take])))
    else:
        result['new'].update(eligible=0,sessions=0)
    return r,result


def report(z,b,existing,tag,p,condition):
    db=z.db
    span=z.spans[p]
    x=CONDITIONS[condition]
    full=condition=='standard' and not (p.isdigit() and p!='2026')
    modes=MAIN if full and tag=='regular' else CORE if condition=='standard' else STRESS
    if p.isdigit() and p!='2026' and tag!='regular':return
    books={}
    meta=dict(group=tag,period=p,condition=condition)
    for mode in modes:
        r,parts=simulation(z,b,mode,tag,span,**x)
        if mode=='base':
            ref=simulate(db,[b,existing],span,**x)
            assert r.offered==ref.offered and len(r.trades)==len(ref.trades)
            np.testing.assert_allclose(r.nav,ref.nav,rtol=0,atol=.0001)
            assert [(v.ix,v.day,v.end,v.qty) for v in r.trades]==[(v.ix,v.day,v.end,v.qty) for v in ref.trades]
            emit('rsPointRef',**meta,n=len(r.trades),offered=r.offered,difference=np.abs(r.nav-ref.nav).max())
        if full and p=='main' and tag=='regular' and mode in ('base','high','peer','first','reset','drop'):
            values=metrics(db,r,True)
        else:
            values=metrics(db,r)
        if len(r.trades)>=10:books[mode]=r
        emit('rsPointBook',**meta,mode=mode,parts=parts,**values)
    if not full or (p not in ('main','recent','2026','before','middle')):return
    names=list(books)
    pairs=[(q,'base') for q in names if q!='base']
    pairs.extend([(v,k) for v,k in CHECKS if v in books and k in books])
    matrix=np.column_stack([np.log1p(v.series()) for v in books.values()])
    lengths=(20,60,120) if p=='main' else (60,)
    for length in lengths:
        if length>len(matrix):continue
        for metric,value in bands(matrix,names,pairs,books['base'].length,length,REPS):
            emit('rsPointRange',**meta,block=length,metric=metric,**value)


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    f=features(db)
    z=flags(db,mon,f)
    ix=np.flatnonzero(f.only&f.rsi5)
    for p,(a,last) in z.spans.items():
        take=(z.t>=a)&(z.t<last)
        count=lambda q:int((take&q).sum())
        dates=lambda q:len(np.unique(z.t[take&q]))
        source=count(z.orig)
        emit('rsPointPool',period=p,observations=take.sum(),rsi=source,rsiDays=dates(z.orig),
              overlap=count(z.overlap),daysBoth=len(set(z.t[take&z.orig])&set(z.t[take&z.high])),
              members={k:count(v) for k,v in z.mask.items()},dates={k:dates(v) for k,v in z.mask.items()})
    for tag in ('regular','hard'):
        b=plan(db,top,tag).opening
        ref=replace(recovery(db,f,z.v,ix,tag)['ten'],daily=2)
        for p in z.spans:
            report(z,b,ref,tag,p,'standard')
        if tag=='regular':
            for add in ('thin','small','large'):
                report(z,b,ref,tag,'main',add)
