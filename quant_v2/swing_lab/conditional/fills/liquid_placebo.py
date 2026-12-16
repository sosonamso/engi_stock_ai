"""Pooled account controls. Keep the ledger blind to tomorrow when sampling."""
from dataclasses import dataclass
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
from ...evaluate import emit
from ..ledger import simulate
from . import fast
from .deployment import restart_days,outcomes,summary
from .liquid_scores import offer
from .missing import groups

DRAWS=400
METHODS=('shuffle','random','sorted','matched','near','bydate')


@dataclass
class Frame:
    prefix:tuple
    basket:tuple
    control:tuple
    pools:tuple
    nearest:tuple


def prepare(z,b,span):
    db=z.db
    # The same valid-value requirement applies to both target and controls.
    candidates=z.f.only[z.i]&~db.allowed[z.t]
    allorders=offer(z,'liquid',supplement=candidates)
    opening=allorders.src
    i=opening.ids
    active=z.liquid[allorders.local]
    a,last=span
    history=fast.prepare(db,b,opening,last,a)
    days={}
    keys=defaultdict(list)
    missing=0
    for t in range(a,last):
        if db.allowed[t]:continue
        is_b,limit,tickets=history[t]
        if not tickets:
            days[t]=Frame((),(),(),(),())
        else:
            assert not is_b and limit==2
            ids=np.array([q.j for q in tickets])
            obs=i[ids]
            primary=~allorders.extra[ids]
            signal=active[ids]&~primary
            other=~active[ids]&~primary
            assert primary.sum()+other.sum()+signal.sum()==len(tickets)
            assert not np.any(np.diff(primary.astype(int))>0)
            board=z.f.board[obs]
            risk=groups(db.x[obs,32])
            weight=groups(db.x[obs,44])
            high=np.flatnonzero(signal)
            pool=np.flatnonzero(other)
            ref=z.db.x[obs,1:3]
            choices=[]
            nearest=[]
            for j in high:
                same=board[pool]==board[j]
                atr=risk[pool]==risk[j]
                amount=weight[pool]==weight[j]
                close=np.flatnonzero(same&atr&amount)
                similar=np.flatnonzero(same&atr)
                broad=np.flatnonzero(same)
                choices.append((close,similar,broad,np.arange(len(pool))))
                dx=ref[pool]-ref[j]
                nearest.append(dx[:,0]**2+.25*dx[:,1]**2)
            missing+=max(0,len(high)-len(pool))
            days[t]=Frame(tuple(tickets[j] for j in np.flatnonzero(primary)),
                           tuple(tickets[j] for j in high),tuple(tickets[j] for j in pool),
                           tuple(choices),tuple(nearest))
        keys[(db.year[t],z.mon.regime[t])].append(t)
    return SimpleNamespace(z=z,b=b,data=history,days=days,keys=list(keys.values()),
         span=span,years=fast.years(db,span),missing=missing)


def controlled(row,kind,n,rng,track):
    """Use only list order, disjoint pools and predetermined distances."""
    count=min(n,len(row.control))
    if kind=='actual':return row.basket
    if kind=='shuffle':return tuple(row.basket[j] for j in rng.permutation(len(row.basket)))
    if not n or kind=='base':return ()
    if kind=='value':return row.control[:n]
    track[4]+=n-count
    if kind in ('random','sorted','bydate'):
        drawn=rng.choice(len(row.control),size=count,replace=False)
        if kind!='random':drawn.sort()
        return tuple(row.control[j] for j in drawn)
    if kind not in ('matched','near','closest'):raise ValueError('sampling method')
    assert len(row.pools)==n
    fresh=np.ones(len(row.control),bool)
    answer=[]
    for paths,dist in zip(row.pools[:count],row.nearest[:count],strict=True):
        for level,base in enumerate(paths):
            ix=base[fresh[base]]
            if len(ix):break
        assert len(ix)
        track[level]+=1
        if kind in ('near','closest'):
            ix=ix[np.argsort(dist[ix],kind='stable')[:3]]
        j=ix[0] if kind=='closest' else ix[rng.integers(len(ix))]
        fresh[j]=False
        answer.append(row.control[j])
    return tuple(answer)


def replay(context,kind,rng=None):
    seed=context.data.copy()
    dates=context.days
    offers={t:len(row.basket) for t,row in dates.items()}
    track=np.zeros(5,int)
    if kind=='bydate':
        for days in context.keys:
            counts=[offers[t] for t in days]
            for t,n in zip(days,rng.permutation(counts),strict=True):offers[t]=n
    for t,row in dates.items():
        n=offers[t]
        arm=controlled(row,kind,n,rng,track)
        seed[t]=(False,2,row.prefix+arm)
    a=fast.play(seed,context.span[0])
    a['cagr']=100*((1.+a['total']/100)**(1./context.years)-1.)
    return a,seed,track


def benchmark(c):
    db=c.z.db
    values={}
    stamped={}
    error=0.
    for tag,mode in [('base','base'),('actual','liquid')]:
        ref=simulate(db,[c.b,offer(c.z,mode).src],c.span)
        r,q,_=replay(c,tag)
        delta=abs(ref.nav-np.asarray(r['nav']))
        error=max(error,float(delta.max()))
        assert delta.max()<.02 and len(ref.trades)==r['n']
        assert abs(ref.exposure.mean()*100-r['exposure'])<1.e-7
        values[tag]=r
        stamped[tag]=q
    for tag in ('value','closest'):
        values[tag],stamped[tag],_=replay(c,tag)
    return values,stamped,error


def compare(c,p,draws=DRAWS):
    bench,setup,err=benchmark(c)
    base=bench['base']
    current=bench['actual']
    counts=[len(q.basket) for q in c.days.values()]
    emit('rsLCross',period=p,days=len(c.days),active=np.count_nonzero(counts),wanted=sum(counts),missing=c.missing,
          error=err,years=c.years)
    keys=('total','cagr','dd','n','win','exposure','b','r')
    for k,v in bench.items():
        emit('rsLControl',mode=k,period=p,**{field:v[field] for field in keys})
    for j,kind in enumerate(METHODS):
        rng=np.random.default_rng(2602317+len(c.days)*13+j)
        hist=[]
        counts=[]
        for _ in range(draws):
            q,_,used=replay(c,kind,rng)
            hist.append([q[field] for field in keys])
            counts.append(used)
        matrix=np.asarray(hist)
        res={k:np.percentile(v,[.5,2.5,25,50,75,97.5,99.5]) for k,v in zip(keys,matrix.T)}
        x=matrix[:,1]
        risk=matrix[:,2]
        track=np.mean(np.asarray(counts),axis=0)
        emit('rsLPlace',period=p,mode=kind,n=draws,levels=track,observed=current['cagr'],
              delta=current['cagr']-np.median(x),result=res,
              higher=100*(x>current['cagr']).mean(),beat=100*(x>base['cagr']).mean(),
              joint=100*((x>=current['cagr'])&(risk>=current['dd'])).mean(),
              same=100*np.isclose(x,current['cagr'],atol=1.e-6,rtol=0).mean())
    return setup


def restarts(c,table,widths=(63,126,252,504)):
    begin,end=c.span
    for width in widths:
        if end-begin<width:continue
        starts=np.array(restart_days(c.z.db,begin,end-width))
        ids=np.flatnonzero([t in c.days and c.days[t].basket!=() for t in range(end)])
        exposed=np.array([((ids>=a)&(ids<a+width)).any() for a in starts])
        cache={}
        for name,q in table.items():
            cache[name]=np.asarray([outcomes(fast.play(q,a,stop=a+width)['nav'],width) for a in starts])
        for name,panel in cache.items():
            for tag,ok in [('all',np.ones(len(starts),bool)),('seen',exposed)]:
                if not ok.any():continue
                emit('rsLRestart',mode=name,scope=tag,width=width,
                     **summary(panel[ok],cache['base'][ok]))
