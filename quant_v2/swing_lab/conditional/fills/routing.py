"""Pre-open hybrid entry by known rank, and a T+2 fallback when a broker
cannot express a one-day price-activated capped order. Diagnostic only."""
from dataclasses import replace
import numpy as np
from ...data import O,RAW,SEG,FEE
from ...shortlist import prepare
from ...evaluate import emit
from ..ledger import compare,simulate
from ..statistics import period
from .deployment import capacity
from .execution import plan,rise,source,candles,recovery_arms,bundle
from .friction import PERIODS


def next_open(a,condition):
    """Reserve T's cash and name. T+1 can release but never buy. T+2
    must pass the original T ceiling and current basis check."""
    x=a.base
    z=candles(a.db,x)
    hit=rise(a).fill
    held=z.cl>=x.price-1.e-7
    if condition=='any':enabled=z.good
    elif condition=='all':enabled=hit
    elif condition=='held':enabled=hit&held
    elif condition=='fail':enabled=hit&~held
    else:raise ValueError('condition')
    db=a.db
    t=x.t+2
    bar=db.tape[db.lut[np.minimum(t,db.days-1),x.sid]]
    op=bar[:,RAW]
    valid=enabled&(t<db.days)&(bar[:,SEG]==x.seg)&(op>0)
    valid&=np.isclose(op,bar[:,O]*x.ratio,rtol=1.e-6,atol=0.)
    limit=x.base*1.05
    fill=valid&(op<=limit+1.e-7)&(op<1.28*z.cl)
    cost=1.+a.terms.costs.slip
    zero=np.zeros(len(t),bool)
    later=replace(x,wait=2,day=np.where(fill,t,-1),raw=np.where(fill,op*cost,0.),
                  late=zero,rested=zero,atgap=fill,closed=np.where(enabled,t,t-1),
                  price=np.zeros(len(t)),cap=limit*cost,reserve=limit*cost*(1.+FEE),
                  cancel=np.where(fill,'',np.where(enabled,'noPrice','inactive')))
    return source(a,later,'mark','none')


def mixed(a,names):
    """Mask True = opening. Both branches share a name, seat and cash queue."""
    if names not in ('rank3','rank5','reverse3','reverse5','thinOpen','thickOpen'):
        raise ValueError('mask')
    k=np.concatenate([np.arange(len(row)) for row in a.opening.queue if len(row)])
    if names.startswith(('rank','reverse')):
        ok=k<int(names[-1])
        return ~ok if names.startswith('reverse') else ok
    thick=np.expm1(a.db.x[a.ix,44])*capacity(5)>=a.weights*1.e8
    return thick if names=='thickOpen' else ~thick


def choices(a):
    v=source(a,rise(a))
    dear=source(a,rise(a,style='full'))
    out=dict(B=a.opening,live=v,high=dear)
    for key in ('rank3','rank5','reverse3','reverse5','thinOpen','thickOpen'):
        open_at=mixed(a,key)
        out[key]=replace(v,auction=open_at)
        if key in ('rank3','thinOpen'):out[key+'High']=replace(dear,auction=open_at)
    for mode in ('any','all','held','fail'):out['delay_'+mode]=next_open(a,mode)
    return out


def study(db):
    top=prepare(db)
    for tag,base in recovery_arms(db).items():
        arm=replace(base,daily=2)
        a=plan(db,top,tag)
        u=choices(a)
        b=bundle(u,arm)
        pairs=[(m,'live') for m in b if m not in ('B','live')]
        pairs+=[('rank3','reverse3'),('thinOpen','thickOpen'),('delay_held','delay_any')]
        compare(db,b,PERIODS,'routing',group=tag,control='B',pairs=pairs,curve=('rank3','thinOpen','delay_held'))
        thin={k:v for k,v in b.items() if k in ('B','live','rank3','thinOpen','thickOpen','reverse3','delay_held')}
        for size in (10,100):
            compare(db,thin,('all','prior','test'),'routed'+str(size),group=tag,
                    control='B',ci=False,participation=capacity(5),capital=size*1.e6)
        check=replace(u['live'],auction=np.ones(len(a.ix),bool))
        for p in ('all','prior','test'):
            span=period(db,p)
            ref=simulate(db,b['B'],span)
            test=simulate(db,[check,arm],span)
            np.testing.assert_allclose(ref.nav,test.nav,atol=.01,rtol=1.e-10)
            for k in ('any','all','held','fail'):
                q=u['delay_'+k].y.start
                valid=(q.t>=span[0])&(q.t+2<=span[1])
                emit('rsSecond',group=tag,period=p,mode=k,n=valid.sum(),
                     watching=(valid&(q.closed==q.t+2)).sum(),fills=(valid&q.fill).sum())
