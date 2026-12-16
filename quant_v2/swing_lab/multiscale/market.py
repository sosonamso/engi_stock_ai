"""Cross-Friday transfer. Fit on the same earlier last-calendar-Friday examples."""
from dataclasses import dataclass
from datetime import date
import numpy as np
from ..account import Rule,BASE
from ..evaluate import emit
from ..shortlist import prepare as baseline
from ..lead.signals import leadership,percentiles
from ..rebuild.book import Strategy,replay,TESTS
from ..lead.risk import STRESS,details
from ..rebuild.validation import circular_sum,monthly
from ..joint.accounts import effects
from ..pullback.metrics import auc
from ..data import C
from .bars import calendar,sequence
from .pixels import pictures,learn_image,scramble
from .measure import band
from .walk import train,SPANS
from .universe import is_last,prepare,Events,evaluate
from .recognize import Blocks,BLOCKS
from .cupvalue import common

# With no profit limit or trailing stop this rule reaches time exit.
# Confirm actual terminal exits are time, end or continuity breaks.
HOLD_ONLY=Rule((),stop_factor=1000.)
REPEAT=(18237,37409,102521,73563)
SAMPLES={'last':6,'other':20,'all':26}


@dataclass
class Frames:
    e: Events
    last: np.ndarray
    cost: dict
    target: np.ndarray
    eligible: np.ndarray
    cal: object


def cohort(db):
    cal=calendar(db.dates)
    mask=leadership(db).valid
    last=np.array([is_last(s) for s in db.dates])
    q=mask&(cal.weekday[db.t]==4)&(db.year[db.t]>=2012)
    # Before 2019, only training examples are required.
    ix=np.flatnonzero(q&((db.year[db.t]>=2019)|last[db.t]))
    t,k=db.t[ix],db.sid[ix]
    z=db.tape[db.lut[t,k],C]
    e=Events(ix,t,k,z,t,z,t)
    cost,active,y=prepare(db,e)
    return Frames(e,last[t],cost,y,active&last[t],cal)


def inputs(db,u,frame,mode='path'):
    ids=u.e.ix
    shape=(len(ids),40,8) if mode=='path' else (len(ids),40,40,2)
    seq=np.empty(shape,dtype='f4' if mode=='path' else 'i1')
    for i in range(0,len(ids),9000):
        sl=slice(i,i+9000)
        if mode=='path':seq[sl]=sequence(db,u.cal,ids[sl],frame)
        else:seq[sl]=pictures(db,u.cal,ids[sl],frame)
    if mode=='scramble':seq=scramble(seq)
    if mode=='price':seq[:,32:]=0
    if mode=='volume':seq[:,:32]=0
    return seq


def project(db,u,k,frame,mode='path',**params):
    if mode=='linear':
        opt=dict(kinds=('linear',),x=db.z[u.e.ix])
        x=None
    else:
        opt=dict(kinds=('cnn',)) if mode=='path' else dict(kinds=('image',),learner=learn_image)
        x=inputs(db,u,frame,mode)
    raw=train(Blocks(db),u.e,u.eligible,u.target,x,k,lag=60,years=BLOCKS,
              sample=lambda tr,yr:common(tr,yr,30000),**opt,**params)
    return raw[:,:,0,0]


def market_scores(db,u):
    e=u.e
    scores={}
    for k,frame in [('day','daily'),('week','friday')]:
        scores[k]=project(db,u,k,frame).mean(1)
        scores[k+'Image']=project(db,u,k+'Image',frame,'image').mean(1)
    scores['blend']=.5*(scores['day']+scores['week'])
    scores['images']=.5*(scores['dayImage']+scores['weekImage'])
    scores['low']=-db.x[e.ix,32]
    scores['mom']=e.peak/db.tape[db.lut[e.t-63,e.sid],C]-1.
    scores['B']=db.base[e.ix]
    return scores


def mask_for(u,group):
    if group=='last':return u.last
    if group=='other':return ~u.last
    if group=='all':return np.ones(len(u.e),bool)
    raise ValueError('calendar')


def rank_corr(x,y,z=None):
    """Simple Spearman or partial ranks on this cross section, never a time fit."""
    x=percentiles(x)-.5
    y=percentiles(y)-.5
    if z is not None:
        a=np.column_stack([percentiles(v)-.5 for v in z.T])
        coef=np.linalg.solve(a.T@a+np.eye(a.shape[1])*.00001,a.T@np.column_stack([x,y]))
        x,y=(np.column_stack([x,y])-a@coef).T
    return (x@y)/max(1.e-12,np.sqrt((x@x)*(y@y)))


def diagnostics(db,u,scores,group,period,span):
    e=u.e
    a,b=span
    valid=mask_for(u,group)&(e.t>=a)&(e.t+20<=b)
    fill,net,hard,_=u.cost[20]
    dates=np.unique(e.t[valid])
    tags=list(scores)
    v=[]
    market=[]
    slices=[]
    for t in dates:
        ids=np.arange(*np.searchsorted(e.t,[t,t+1]))
        j=ids[fill[ids]]
        x=e.ix[j]
        controls=np.column_stack([db.x[x][:,[2,3,20,21,32,44]],scores['mom'][j]])
        z=e.ix[ids]
        perf=evaluate([q[ids] for q in scores.values()],u.target[ids,0],net[ids],hard[ids],
                      fill[ids],db.x[z,44])
        partial=[rank_corr(q[j],net[j],controls) for q in scores.values()]
        v.append(np.column_stack([perf,partial]))
        market.append(100*net[ids].mean())
        slices.append(1+(date.fromisoformat(db.dates[t]).day-1)//7)
    m=len(v)
    summaries=np.stack(v)
    avg=summaries.mean(0)
    d=SAMPLES[group]
    ref=tags.index('day')
    sims=circular_sum(summaries.reshape(m,-1),d,4000,63055+a+d).reshape(-1,*avg.shape)/m
    for label,i in [('ic',0),('premium',7),('partial',10),('wide',8)]:
        center=avg[:,i]
        delta=center-center[ref]
        draw=sims[:,:,i]
        joint,_=band(draw-draw[:,ref:ref+1],delta)
        family,_=band(draw,center)
        own=np.percentile(draw,[2.5,97.5],axis=0)
        for j,k in enumerate(tags):
            emit('mxMarketCI',group=group,mode=k,period=period,metric=label,block=d,point=center[j],
                 diff=delta[j],interval=own[:,j],joint=joint[:,j],family=family[:,j])
    for j,k in enumerate(tags):
        r=summaries[:,j]
        data=avg[j]
        emit('mxTransfer',period=period,mode=k,group=group,n=valid.sum(),dates=m,fill=(valid&fill).sum(),
             ic=data[0],auc=data[1],ten=data[2],decile=data[3],hard=data[4],win=data[6],premium=data[7],
             wide=data[8],costly=data[9],partial=data[10],market=np.mean(market),
             beat=(r[:,7]>0).sum(),trim=np.sort(r[:,7])[:-3].mean(),positive=(r[:,0]>0).sum())
        if group=='all':
            for h in range(1,6):
                z=r[np.asarray(slices)==h]
                if len(z)<5:continue
                emit('mxWeekOfMonth',period=period,mode=k,slot=h,dates=len(z),ic=z[:,0].mean(),
                     premium=z[:,7].mean(),wide=z[:,8].mean())


def queues(db,u,table):
    e=u.e
    result={k:[[] for _ in db.dates] for k in table}
    for t in np.unique(e.t[db.year[e.t]>=2020]):
        ids=np.arange(*np.searchsorted(e.t,[t,t+1]))
        z=e.ix[ids]
        assert all(np.isfinite(s[ids]).all() for s in table.values())
        for k,s in table.items():
            order=np.lexsort((-db.x[z,44],-s[ids]))
            result[k][t]=z[order[:10]].tolist()
    return result


def account(db,rows,span,group,execution,rule=HOLD_ONLY,daily=None):
    if daily is None:daily=10 if group=='last' else 3
    q=[v if len(v) and (group=='all' or is_last(db.dates[t])==(group=='last')) else []
       for t,v in enumerate(rows)]
    z=replay(db,Strategy(q,rule=rule,daily=daily),span,execution)
    if rule==HOLD_ONLY:
        assert all(t.reason in ('time','break','end') for t in z.trades)
    return z


def info(db,r):
    m=details(r)
    names,cnt=np.unique([db.sid[t.ix] for t in r.trades],return_counts=True)
    total=np.array([t.proceeds-t.cost for t in r.trades])
    return {k:m[k] for k in ('n','offered','total','cagr','dd','sharpe','deep','risk','win','avg',
                              'pf','loss','gain','tail','worst','worstday','exposure','turn','days',
                              'stop','target','break','time','cash','end')}|dict(
        names=len(names),topWeight=100*np.sort(cnt)[-5:].sum()/max(1,len(total)),
        topCash=np.sort(total)[-5:].sum(),capital=r.nav[-1])


def ledgers(db,allrows,group,period,span):
    for test in ('strict','hard','delay','exit'):
        books={}
        for k,rows in allrows.items():
            z=account(db,rows,span,group,STRESS['strict' if test=='exit' else test],
                      rule=BASE if test=='exit' else HOLD_ONLY)
            books[k]=z
            extra={'month':monthly(db,z)} if test=='strict' and period=='since' else {}
            emit('mxMarketAccount',group=group,period=period,rule=test,mode=k,**info(db,z),**extra)
        if test=='strict':
            x=np.column_stack([np.log1p(r.series()) for r in books.values()])
            pairs=[(k,j) for j in ('day','low','B') for k in
                   ('day','blend','dayImage','images','weekImage','week') if k!=j]
            for b in (20,60):
                for r in effects(x,z.length,list(books),pairs,b,4000):
                    emit('mxMarketBookCI',period=period,group=group,block=b,**r)


def study(db):
    top=baseline(db)
    u=cohort(db)
    s=market_scores(db,u)
    rows=queues(db,u,s)
    for period,years in SPANS.items():
        span=db.span(*years)
        for group in SAMPLES:
            diagnostics(db,u,s,group,period,span)
            ledgers(db,rows,group,period,span)
