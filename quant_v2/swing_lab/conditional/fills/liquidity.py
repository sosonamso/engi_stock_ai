"""Stress a retrospectively selected rule for choosing the entry route.
Use anonymous groups only. Nothing in this study submits or schedules orders.
"""
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ...shortlist import prepare
from ...rebuild.validation import circular_sum
from ..ledger import compare,simulate
from ..opportunity import labels
from ..statistics import period
from .execution import plan,source,rise,recovery_arms,bundle
from .deployment import capacity,restart_days,outcomes,summary
from .inception import sample
from .attribution import detail
from .routing import mixed
from . import fast

PERIODS=('all','old','prior','test',('20260101','20261214'))
NOTIONAL=(10,25,30,50,75,100,125,150,200,300)


def route(a,amount,flat=False):
    if amount<=0:raise ValueError('amount')
    cash=(.1 if flat else a.weights)*1.e6*amount
    return np.expm1(a.db.x[a.ix,44])*capacity(5)>=cash


def group_draw(x,base,wait,mask,first,last):
    """Equal-weight offer EV with no capital compounding. Time resampling
    uses trading days, not a random draw among overlapping stock trades."""
    allowed=(x>=first)&(x+HOLD<=last)
    g=100*(wait-base)
    agg=np.zeros((last-first+1,4))
    result={}
    for i,(key,is_high) in enumerate([('liquid',True),('thin',False)]):
        use=(mask==is_high)&allowed
        if use.sum()<10:return {}
        np.add.at(agg[:,i*2],x[use]-first,1)
        np.add.at(agg[:,i*2+1],x[use]-first,g[use])
        result[key]=dict(n=use.sum(),opening=100*base[use].mean(),
                         delayed=100*wait[use].mean(),delta=g[use].mean())
    result['interaction']=result['thin']['delta']-result['liquid']['delta']
    result['vsBase']=g[allowed&~mask].sum()/allowed.sum()
    result['vsWait']=-g[allowed&mask].sum()/allowed.sum()
    q=circular_sum(agg,60,4000,58164)
    ok=(q[:,0]>0)&(q[:,2]>0)
    lo,hi=q[ok,1]/q[ok,0],q[ok,3]/q[ok,2]
    if ok.mean()>.95:
        for values,key in zip((lo,hi),('liquid','thin')):
            result[key]['ci']=np.percentile(values,[2.5,97.5])
        result['ci']=np.percentile(hi-lo,[2.5,97.5])
    return result


def compare_rule(db,a,arm,s,mask,tag):
    choice=replace(s,auction=mask)
    core={'B':a.opening,'live':s,'hybrid':choice,
          'reverse':replace(s,auction=~mask),
          'flat':replace(s,auction=route(a,100,True)),
          'high':replace(source(a,rise(a,style='full')),auction=mask)}
    sorted_ix=np.argsort(-db.x[a.ix,44].reshape(-1,10),axis=1,kind='stable')
    rank=np.argsort(sorted_ix,axis=1).ravel()
    count=mask.reshape(-1,10).sum(axis=1).repeat(10)
    core.update(top5=replace(s,auction=rank<5),equalCount=replace(s,auction=rank<count))
    for k,flag in [('liquid',True),('thin',False)]:
        keep=mask==flag
        core[k+'Only']=replace(choice,queue=[[j for j in row if keep[j]] for row in choice.queue])
    pairs=[(k,'live') for k in core if k not in ('B','live')]
    pairs+=[('hybrid',k) for k in core if k not in ('B','live','hybrid')]
    compare(db,bundle(core,arm),PERIODS,'liquidity',group=tag,control='B',
            curve=('B','live','hybrid'),pairs=pairs)
    base=labels(db,a.opening,a.ix)
    wait=labels(db,s,a.ix)
    for p in PERIODS:
        diff=group_draw(base.t,base.gain,wait.gain,mask,*period(db,p))
        if diff:emit('rsTurnover',period=p,group=tag,**diff)
        detail(db,a,choice,p,arm,tag)


def stress(db,a,arm,s,tag):
    for amount in NOTIONAL:
        m=route(a,amount)
        z=replace(s,auction=m)
        for size in ([100,amount] if amount in (10,30,300) else [100]):
            for minutes in (0,5):
                for p in PERIODS:
                    first,last=period(db,p)
                    sample=(a.base.t>=first)&(a.base.t<last)
                    r=simulate(db,[z,arm],(first,last),capital=1.e6*size,participation=capacity(minutes))
                    stats=r.metrics()
                    fields='n cagr dd win exposure avg total'.split()
                    emit('rsThreshold',period=p,group=tag,size=size,reference=amount,minutes=minutes,
                         opening=100*m[sample].mean(),**{k:stats[k] for k in fields})


def permute(mask,weights,years,rng,style):
    """Ordering of original tickets and associated liquidity never change."""
    m=mask.reshape(-1,10)
    if style=='day':return rng.permuted(m,axis=1).ravel()
    z=m.copy()
    if style=='risk':
        for cap in (.05,.1):
            take=(weights==cap).reshape(m.shape)
            count=2 if cap==.05 else 8
            assert (take.sum(1)==count).all()
            z[take]=rng.permuted(m[take].reshape(len(m),count),axis=1).ravel()
    elif style=='rank':
        for y in np.unique(years):
            take=years==y
            z[take]=rng.permuted(m[take],axis=0)
    else:raise ValueError('style')
    return z.ravel()


def combine(left,right,flag):
    """Use original ticket for a route. Queue, issuer, sizing and cost are
    precomputed once, but the cash ledger runs again after each permutation."""
    return [(b,n,[a if flag[c.j] else c for a,c in zip(u,v)] if b else u)
            for (b,n,u),(_,_,v) in zip(left,right)]


def stats(db,b,span):
    res=fast.play(b,span[0])
    c=100*((1.+res['total']/100)**(1./fast.years(db,span))-1.)
    return c,res['dd'],res['exposure'],res['n']


def replay(db,a,s,arm,mask,p,rng,tag):
    first,last=span=period(db,p)
    # Use the same local index for the opening and intraday books.
    auction=replace(s,auction=np.ones(len(mask),bool))
    books=[fast.prepare(db,z,arm,last,first) for z in (auction,s)]
    for l,r in zip(*books):
        assert l[:2]==r[:2] and len(l[2])==len(r[2])
        for x,y in zip(l[2],r[2]):
            assert x.k==y.k and x.cap==y.cap and x.liquidity==y.liquidity
    target=combine(*books,mask)
    actual=stats(db,target,span)
    yr=db.year[a.base.t.reshape(-1,10)[:,0]]
    # Compare regular ledger also for actual route and a shuffled one.
    # For sensitivity across years restrict the shuffle to eligible
    # offers. A partial-calendar last year has no unobserved next quotes.
    allowed=(a.base.t.reshape(-1,10)[:,0]>=first)&(a.base.t.reshape(-1,10)[:,0]<last)
    years=np.where(allowed,yr,-1)
    for style in ('day','risk','rank'):
        trials=400 if p=='all' else 200
        draws=[]
        err=0.
        for n in range(trials):
            m=permute(mask,a.weights,years,rng,style)
            b=combine(*books,m)
            if n==0:
                for z,y in [(m,b),(mask,target)]:
                    normal=simulate(db,[replace(s,auction=z),arm],span)
                    fast_path=fast.play(y,first)
                    np.testing.assert_allclose(normal.nav,fast_path['nav'],atol=.01,rtol=1.e-10)
                    err=max(err,abs(normal.nav-fast_path['nav']).max())
            draws.append(stats(db,b,span))
        calc=np.asarray(draws)
        emit('rsTurnShuffle',period=p,group=tag,mode=style,n=len(draws),actual=actual,
             atLeast=(calc[:,0]>=actual[0]).sum(),safer=(calc[:,1]>=actual[1]).sum(),
             both=((calc[:,0]>=actual[0])&(calc[:,1]>=actual[1])).sum(),error=err,
             distribution=np.percentile(calc,[5,25,50,75,95],axis=0).T)
    return books


def adjust(book,flag,where):
    """Matched minimum or asymmetric caps for B. R2 remains identical
    across the auctions in the latter two cases."""
    if where=='base':return book
    if where not in ('both','early','late'):raise ValueError('cap')
    ratio=capacity(5)/capacity(0)
    keep=where=='early'
    def limit(b,x):
        if where=='both' or (b and flag[x.j]!=keep):
            return replace(x,liquidity=x.liquidity*ratio)
        return x
    return [(b,n,[limit(b,x) for x in q]) for b,n,q in book]


def windows(db,books,mask,tag):
    first,last=period(db,'all')
    paths=[('open',books[0],np.ones(len(mask),bool)),
           ('wait',books[1],np.zeros(len(mask),bool)),
           ('hybrid',combine(*books,mask),mask)]
    months=restart_days(db,first,last)
    for where in ('base','both','early','late'):
        data=[]
        for k,q,m in paths:
            z=adjust(q,m,where)
            data.append((z,stats(db,z,(first,last))))
        for width in (252,756):
            for freq,sequence in sample(first,last,width,months).items():
                if freq=='daily':continue
                v=[]
                for q,stats0 in data:
                    v.append(np.array([outcomes(fast.play(q,t,stop=t+width)['nav'],width)
                                       for t in sequence]))
                for k,i in [('B',0),('live',1),('best',2)]:
                    comp=np.where((v[0][:,0]>v[1][:,0])[:,None],v[0],v[1]) if i==2 else v[i]
                    res=summary(v[2],comp)
                    emit('rsTurnWindow',group=tag,mode=where,control=k,width=width,step=freq,
                         a=data[0][1],b=data[1][1],mix=data[2][1],**res)


def study(db):
    top=prepare(db)
    for tag,rsi in recovery_arms(db).items():
        a=plan(db,top,tag)
        m=route(a,100)
        np.testing.assert_array_equal(m,mixed(a,'thickOpen'))
        s=source(a,rise(a))
        arm=replace(rsi,daily=2)
        compare_rule(db,a,arm,s,m,tag)
        stress(db,a,arm,s,tag)
        rng=np.random.default_rng(761603)
        for p in (('all','prior','test') if tag=='regular' else ('all',)):
            books=replay(db,a,s,arm,m,p,rng,tag)
            if p=='all':windows(db,books,m,tag)
