"""Measure the cost of changing B's queue and forecast information beyond ATR."""
import numpy as np
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..lead.risk import attribute,details
from ..pullback.model import sigmoid,logit
from ..pullback.metrics import auc
from ..rebuild.book import Strategy,TESTS,replay
from ..rebuild.validation import circular_sum
from .walk import Score,SPANS
from .bars import calendar
from .measure import compare,band
from .bqueue import snapshot,usable,outcomes,algorithms,reorder,contrast


def combine(db,e,features,eligible,y):
    """All model inputs used for fitting are out of year too."""
    p=np.full(len(e),np.nan)
    valid=np.isfinite(features).all(1)
    for yr in range(2020,2027):
        a,b=db.span(yr,yr)
        q=eligible&valid&(e.t+20<a)
        te=valid&(e.t>=a)&(e.t<=b)
        if not te.any():continue
        assert q.sum()>100 and e.t[q].max()+20<a
        x=features[q]
        mean=x.mean(0)
        std=x.std(0).clip(.0001)
        def design(x):
            return np.column_stack([np.ones(len(x)),np.clip((x-mean)/std,-5,5)])
        z=design(x)
        d=np.r_[.00001,np.full(x.shape[1],.01*len(x))]
        coef=np.zeros(z.shape[1])
        for _ in range(15):
            v=sigmoid(z@coef)
            grad=z.T@(v-y[q])+coef*d
            hess=z.T@((v*(1-v))[:,None]*z)+np.diag(d)
            coef-=np.clip(np.linalg.solve(hess,grad),-1,1)
        p[te]=sigmoid(design(features[te])@coef)
    return Score(p,p,np.zeros(len(e),bool))


def matched(t,atr,y,forecasts,span,period):
    """A win means the higher score assigned to the actual large loss.
    Compare ALL discordant pairs, weighted equally per eligible day.
    """
    a,b=span
    tags=['atr',*forecasts]
    table=np.column_stack([atr]+[v for v in forecasts.values()])
    daily=np.zeros((b-a+1,len(tags)+1))
    n=0
    for d in np.unique(t):
        i=np.flatnonzero((t==d)&y)
        j=np.flatnonzero((t==d)&~y)
        x,z=np.where(np.abs(atr[i,None]-atr[j])<=.005)
        if not len(x):continue
        n+=len(x)
        gap=table[i[x]]-table[j[z]]
        daily[d-a,:]=np.r_[1.,((gap>0)+.5*(gap==0)).mean(0)]
    if n<10:return
    point=daily[:,1:].sum(0)/daily[:,0].sum()
    for k in (20,60):
        sim=circular_sum(daily,k,4000,93265+a+k)
        keep=sim[sim[:,0]>0]
        result=keep[:,1:]/keep[:,:1]
        joint,single=band(result-result[:,:1],point-point[0])
        for i,tag in enumerate(tags):
            emit('mxRiskPair',period=period,mode=tag,n=n,dates=daily[:,0].sum(),
                 auc=point[i],diff=point[i]-point[0],joint=joint[:,i],block=k,
                 own=np.percentile(result[:,i],[2.5,97.5]),marginal=single[:,i])


def scores(db,e,mask,net,deep,span,p,books):
    a,b=span
    ready=(e.t>=a)&(e.t+20<=b)&mask
    for label,selected in [('offers',ready),('B',ready&np.isin(e.ix,[u.ix for u in books['B'].trades])),
                           ('low',ready&np.isin(e.ix,[u.ix for u in books['low'].trades]))]:
        y=net[selected]<=-.08
        t=e.t[selected]
        table={k:v.p[selected] for k,v in deep.items()}
        if y.sum()<6:continue
        for rec in compare(t,y,table,span,'atr'):
            v=deep[rec['mode']]
            emit('mxRisk',period=p,group=label,control='atr',raw=auc(y,v.raw[selected]),**rec)
        if label=='offers':
            matched(t,db.x[e.ix[selected],32],y,{k:v.raw[selected] for k,v in deep.items()
                                                  if k!='atr'},span,p)


def portfolio(db,orders,models):
    specs={'B':Strategy(orders)}
    omitted={}
    for name,queue in models.items():
        gone={j for t,r in enumerate(orders) for j in r if j not in queue[t]}
        specs[name]=Strategy(queue)
        specs[name+'Half']=Strategy(orders,lambda j,s=gone:.05 if j in s else .10)
        omitted[name]=gone
        omitted[name+'Half']=gone
    return specs,omitted


def starting(db,specs):
    # Quarterly starts and exactly twelve complete calendar months.
    m=np.asarray([int(x[:4])*12+int(x[4:6])-1 for x in db.dates])
    cases={}
    for j in range(2020*12,int(m[-1])-11,3):
        sel=np.flatnonzero((m>=j)&(m<j+12))
        if len(sel)<200:continue
        span=(sel[0],sel[-1])
        for name,spec in specs.items():
            book=replay(db,spec,span,TESTS['strict'])
            cases.setdefault(name,[]).append([book.metrics()['total'],book.metrics()['dd'],
                                               sum(u.pnl<=-.08 for u in book.trades)])
    for k,v in cases.items():
        results=np.asarray(v)
        gap=results-np.asarray(cases['low'])
        emit('mxStarts',mode=k,n=len(results),summary=np.percentile(results,[10,50,90],axis=0),
             delta=np.percentile(gap,[10,50,90],axis=0),more=(gap>1.e-7).sum(0),
             equal=(np.abs(gap)<=1.e-7).sum(0),less=(gap< -1.e-7).sum(0))


def audit(db,top,e,net,models):
    low=low_atr(db,top)
    u={k:reorder(top,e,v.raw,low,'trim') for k,v in models.items() if k!='atr'}
    specs,drops=portfolio(db,top,{'low':low,**u})
    for p,years in SPANS.items():
        span=db.span(*years)
        for test in ('strict','capped'):
            books={key:replay(db,spec,span,TESTS[test]) for key,spec in specs.items()}
            if test=='strict':
                scores(db,e,np.isfinite(net),net,models,span,p,books)
                compare_names=[(k,'low') for k in books if k!='low']
                contrast(books,compare_names,p,'resize')
            for key,book in books.items():
                emit('mxResize',mode=key,period=p,rule=test,**details(book))
                if key in ('B','low') or test=='capped':continue
                for ctrl in ('B','low'):
                    emit('mxAttribute',mode=key,period=p,control=ctrl,
                         **attribute(db,books[ctrl],book,drops[key]))
    starting(db,specs)


def study(db):
    top=prepare(db)
    cal=calendar(db.dates)
    sample=snapshot(db,top)
    net,code,y=outcomes(db,sample)
    keep=usable(db,sample,cal)
    rank=np.arange(len(sample))[keep]%10
    e=sample.subset(keep)
    net=net[keep]
    ok=np.isfinite(net)
    allmodels=algorithms(db,e,y[keep],ok,cal,rank)['deep']
    table={k:allmodels[k] for k in ('atr','tab','day','week','blend')}
    atr=np.log(db.x[e.ix,32])
    x=np.column_stack([atr,rank,logit(table['atr'].raw)])
    forecasts=np.column_stack([logit(table[k].raw) for k in ('day','week','tab')])
    for key,features in [('simple',x),('combined',np.column_stack([x,forecasts]))]:
        table[key]=combine(db,e,features,ok,net<=-.08)
    audit(db,top,e,net,table)
