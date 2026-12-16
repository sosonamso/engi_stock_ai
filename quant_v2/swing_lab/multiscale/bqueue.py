"""The untouched B strategy with an additional research-only ordering layer."""
import math
import numpy as np
from ..account import Lot,BASE
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..data import SEG,C,H,L,O,RAW,HOLD,VOL
from ..pullback.events import Events
from ..rebuild.book import Strategy,TESTS,replay
from ..rebuild.validation import monthly
from ..lead.risk import STRESS,details,tail_stats
from ..joint.accounts import effects
from .bars import calendar,bounds,sequence
from .walk import train,forecasts,SPANS
from .measure import compare
from .pixels import pictures,learn_image


def snapshot(db,orders):
    ix=np.array([j for row in orders for j in row],int)
    t=db.t[ix]
    sid=db.sid[ix]
    v=db.tape[db.lut[t,sid],C]
    assert np.all(np.diff(t)>=0)
    return Events(ix,t,sid,v,t,v,t)


def usable(db,e,cal):
    start,_=bounds(cal,e.t,40,'week')
    # Require exactly the price prefix used, including the preceding close.
    good=np.ones(len(e),bool)
    for i in range(0,len(e),1024):
        q=slice(i,i+1024)
        begin=np.minimum(start[q,0]-1,e.t[q]-40)
        days=np.maximum(e.t[q,None]-np.arange(206),begin[:,None])
        assert np.all(days[:,-1]==begin)
        v=db.tape[db.lut[days,e.sid[q,None]]]
        good[q]=((v[:,:,SEG]==v[:,0,SEG,None])&(v[:,:,SEG]>0)&
                 (v[:,:,VOL]>0)&(v[:,:,L]>0)).all(1)
    return good


def outcomes(db,e):
    """One unit of each offer. Never used to drop a name at prediction time."""
    rule=TESTS['strict']
    net=np.full(len(e),np.nan)
    exit_target=np.zeros(len(e),bool)
    code=np.full(len(e),'short',dtype='U9')
    for i in np.flatnonzero(e.t+HOLD<db.days):
        j,d,k=e.ix[i],e.t[i],e.sid[i]
        prev,bar=db.tape[db.lut[d:d+2,k]]
        limit=prev[C]*(1.+rule.ceiling)
        if (not bar[SEG] or bar[SEG]!=prev[SEG] or not 0<bar[O]<=limit
                or bar[RAW]>limit*prev[RAW]/prev[O]
                or not math.isclose(bar[RAW]/bar[O],prev[RAW]/prev[O],rel_tol=1.e-6)):
            code[i]='miss'
            continue
        lot=Lot(db,j,d+1,bar,1,BASE,rule.costs)
        code[i]='locked'
        for t in range(d+1,d+HOLD+1):
            sold=lot.update(t,last=False)
            if sold:
                net[i]=sold.pnl
                code[i]=sold.reason
                exit_target[i]=sold.reason=='target'
                break
    y=np.column_stack([net>0,net<=-.08,exit_target,net<=-.05]).astype('f4')
    return net,code,y


def reorder(top,e,values,prior,kind):
    """If any input is absent the entire day reverts to a frozen fallback."""
    lookup={j:v for j,v in zip(e.ix,values) if np.isfinite(v)}
    result=[]
    for i,row in enumerate(top):
        if not all(j in lookup for j in row):
            picked=prior[i]
        elif kind=='trim':
            selected=set(sorted(row,key=lookup.get)[:8])
            picked=[j for j in row if j in selected]
        elif kind=='rerank':
            picked=sorted(row,key=lookup.get,reverse=True)
        elif kind=='lowprofit':
            picked=sorted(prior[i],key=lookup.get,reverse=True)
        else:raise ValueError('queue')
        result.append(picked)
    return result


def reconcile(book,e,net):
    m={i:n for i,n in zip(e.ix,net)}
    lots=[sold for sold in book.trades if sold.end<book.last and sold.day+HOLD-1<book.last
          and sold.end<sold.day+HOLD]
    for sold in lots:
        assert math.isclose(m[sold.ix],sold.pnl,abs_tol=2.e-10)
    return len(lots)


def account_metrics(db,book):
    v=details(book)
    curve=monthly(db,book)
    v['months']=curve
    r=np.sort([(t.proceeds-t.cost)/book.nav[t.day-book.t0] for t in book.trades])
    v['largest']=[r[-j:].sum()*100 for j in (3,5,10)]
    return v


def contrast(books,pairs,period,tag='B',reps=4000):
    names=list(books)
    x=np.column_stack([np.log1p(r.series()) for r in books.values()])
    for d in (20,60):
        for rec in effects(x,books[names[0]].length,names,pairs,d,reps):
            emit('mxLedgerCI',period=period,group=tag,block=d,**rec)
        if tag=='B':
            for rec in tail_stats(books,d,reps):
                emit('mxLossCI',period=period,block=d,**rec)


def labels_audit(db,allrows,net,code,eligible,period,span):
    a,b=span
    q=(allrows.t>=a)&(allrows.t<=b)
    active=np.bincount(allrows.t[q],minlength=db.days)>0
    missing=active&(np.bincount(allrows.t[~eligible],minlength=db.days)>0)
    emit('mxBLabels',period=period,n=q.sum(),days=active.sum(),fallback=missing.sum(),
         incomplete=(q&~eligible).sum(),scored=(q&eligible).sum(),observed=(q&np.isfinite(net)&
          (allrows.t+HOLD<=b)).sum(),censored=(q&(allrows.t+HOLD>b)).sum(),
         failure={k:(q&(allrows.t+HOLD<=b)&(code==k)).sum() for k in ['miss','locked','break']})


def algorithms(db,e,y,filled,cal,rank):
    static=np.column_stack([db.z[e.ix],db.breadth[e.t],np.log(db.x[e.ix,32]),
                            db.base[e.ix],rank/9.])
    def fit(k,seq=None,**opts):
        return train(db,e,filled,y,seq,k,lag=HOLD,metric=1,**opts)
    raw=dict(atr=fit('atr',x=static[:,[52]],kinds=('linear',)),
             tab=fit('tab',x=static,kinds=('linear',)))
    for key,frame in [('day','daily'),('week','week')]:
        raw[key]=fit(key,sequence(db,cal,e.ix,frame))
        raw[key+'Image']=fit(key+'Image',pictures(db,cal,e.ix,frame),
                            learner=learn_image,kinds=('image',))
    raw['blend']=(raw['day']+raw['week'])/2
    raw['images']=(raw['dayImage']+raw['weekImage'])/2
    raw['hybrid']=(raw['blend'].mean(2,keepdims=True)+raw['images']+raw['tab'])/3.
    return {k:forecasts(db,e,filled,y,raw,lag=HOLD,head=j)
            for j,k in enumerate(('profit','deep','target','loss'))}


def accounts(db,top,matrix,e,allrows,net,code,full):
    low=low_atr(db,top)
    policies=dict(B=top,low=low)
    for key,q in matrix['deep'].items():
        if key=='atr':continue
        policies[key]=reorder(top,e,q.raw,low,'trim')
    main=list(policies)
    for k in ('day','week','blend','images','tab','hybrid'):
        v=matrix['profit'][k].raw
        policies[k+'Win']=reorder(top,e,v,top,'rerank')
        policies[k+'Low']=reorder(top,e,v,low,'lowprofit')
    for p,years in SPANS.items():
        a,b=span=db.span(*years)
        labels_audit(db,allrows,net,code,full,p,span)
        for test in ('strict','hard','delay'):
            books={}
            for name,orders in policies.items():
                if test!='strict' and name not in main:continue
                r=replay(db,Strategy(orders),span,STRESS[test])
                books[name]=r
                stats=account_metrics(db,r)
                if test=='strict':
                    stats['checked']=reconcile(r,allrows,net)
                    if p!='since':stats.pop('months')
                else:stats.pop('months')
                emit('mxLedger',group='B',period=p,mode=name,rule=test,**stats)
            if test=='strict':
                primary={k:books[k] for k in main}
                contrast(primary,[(k,j) for j in ['B','low'] for k in main if k!=j and k!='B'],p)
        ix=(e.t>=a)&(e.t+HOLD<=b)&np.isfinite(net[full])
        for y0,key in [(net[full]>0,'profit'),(net[full]<=-.08,'deep'),
                       (code[full]=='target','target'),(net[full]<=-.05,'loss')]:
            table={k:v.p[ix] for k,v in matrix[key].items()}
            for rec in compare(e.t[ix],y0[ix],table,span,'day'):
                emit('mxQueue',period=p,group=key,control='day',**rec)
        for name in main:
            if name=='B':continue
            kept={i for row in policies[name] for i in row}
            keptlow={i for row in low for i in row}
            use=(allrows.t>=a)&(allrows.t+HOLD<=b)
            offered=np.array([j in kept for j in allrows.ix])
            lowyes=np.array([j in keptlow for j in allrows.ix])
            for part,ok in [('retained',offered),('dropped',~offered),
                            ('vsLow',offered&~lowyes),('lowOnly',lowyes&~offered)]:
                y0=net[ok&use&np.isfinite(net)]
                if len(y0)<10:continue
                emit('mxExclusions',period=p,mode=name,group=part,offered=(ok&use).sum(),n=len(y0),
                     win=100*(y0>0).mean(),deep=100*(y0<=-.08).mean(),ev=100*y0.mean())
    for yr in range(2020,2027):
        for k in main:
            book=replay(db,Strategy(policies[k]),db.span(yr,yr),TESTS['strict'])
            emit('mxFresh',group='B',year=yr,mode=k,**details(book))


def study(db):
    cal=calendar(db.dates)
    top=prepare(db)
    allrows=snapshot(db,top)
    assert len(allrows)%10==0 and all(len(r) in (0,10) for r in top)
    net,code,y=outcomes(db,allrows)
    full=usable(db,allrows,cal)
    rank=np.arange(len(allrows))%10
    e=allrows.subset(full)
    fitted=algorithms(db,e,y[full],np.isfinite(net[full]),cal,rank[full])
    accounts(db,top,fitted,e,allrows,net,code,full)
