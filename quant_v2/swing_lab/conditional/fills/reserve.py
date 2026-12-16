"""Monitor a hypothetical hold at each *known* close, independently of actual sales."""
from dataclasses import replace
from collections import defaultdict
import numpy as np

from ..ledger import simulate
from .deployment import capacity
from .stop_touch import attribution,split

MODES=('close','low','same','one','pause','shadow')


class Held:
    """Recognize the proceeds when sold. The ledger can spend them only on release."""
    def __init__(self,low,old,state):
        self.low=low
        self.shadow=old
        self.state=state
        self.cost=low.cost
        self.sale=None
        self.last=low.t-1
        if self.cost!=old.cost or low.qty!=old.qty:raise ValueError('entry')

    def update(self,t,last):
        if t!=self.last+1:raise ValueError('chronology')
        self.last=t
        z=self.state
        mode=z.mode
        active=self.shadow.update(t,last) is None
        if self.sale is None:
            self.sale=self.low.update(t,last)
            if self.sale is None:
                if not active:raise ValueError('changed time')
                self.left,self.raw,self.mark=self.low.left,self.low.raw,self.low.mark
                return None
            if not active:return self.sale
            if self.low.event is None or self.sale.reason!='stop':raise ValueError('event')
            z.alerts.add(t)
            z.earlier+=1
            if mode=='same':
                if self.low.k in z.old:raise ValueError('repeat hold')
                z.old[self.low.k]=(self.shadow,t)
            if mode in ('same','pause'):return self.sale
        if active and (mode=='shadow' or (mode=='one' and self.sale.end==t)):
            assert self.sale.proceeds>=0 and not last
            self.raw,self.left,self.mark=self.sale.proceeds,1,1.
            # Entry-day exposure is measured before the day's sales. The
            # idle balance is present next session up to and including release.
            z.idle[t+1]+=self.sale.proceeds
            z.seats+=1
            return None
        return self.sale


class Control:
    def __init__(self,db,arms,close,low,mode):
        if mode not in MODES:raise ValueError('rule')
        self.db,self.mode=db,mode
        self.close,self.low=arms[close],arms[low]
        self.map={i:j for j,i in enumerate(self.low.ids)}
        self.alerts=set()
        self.banned=set()
        self.earlier=0
        self.old={}
        self.seats=0
        self.idle=defaultdict(float)

    def until_close(self,k,t):
        if k not in self.old:return False
        shadow,at=self.old[k]
        if t<at:raise ValueError('time reversal')
        for d in range(at+1,t+1):
            if shadow.update(d,False) is not None:
                del self.old[k]
                return False
        self.old[k]=(shadow,t)
        return True

    def cap(self,i):
        # The queue is prepared at t. No access to t+1.
        t,k=self.db.t[i],self.db.sid[i]
        if self.mode=='pause' and t in self.alerts or self.mode=='same' and self.until_close(k,t):
            self.banned.add(t)
            return 0.
        return self.low.cap[self.map[i]]

    def activate(self,order,db,t,bar):
        low=self.low.on_fill(order,db,t,bar)
        old=self.close.on_fill(order,db,t,bar)
        return Held(low,old,self)

    def source(self):
        if self.mode in ('close','low'):return getattr(self,self.mode)
        return replace(self.low,cap=self.cap,on_fill=self.activate)

    def run(self,span,m,other):
        r=simulate(self.db,[self.source()]+list(other),span,participation=capacity(m))
        assert r.checks['minCash']>-.01 and not r.checks['unresolved']
        idle=np.zeros_like(r.exposure)
        for t,money in self.idle.items():
            assert r.t0<t<=r.last
            i=t-r.t0
            idle[i]=money/r.nav[i]
        r.exposure-=idle
        assert r.exposure.min()>-1.e-8 and r.exposure.max()<=1.+1.e-8
        r.idle=100.*idle.mean()
        r.earlier=self.earlier if self.mode not in ('close','low') else None
        r.paused=len(self.banned)
        r.held=self.seats
        return r


def summary(key,items):
    q=dict(part=key,n=len(items))
    if len(items)>=10:
        a=np.array(items)
        q.update(dict(zip('direct placement total cost0 cost1'.split(),a[:,:5].sum(0)/1.e6,strict=True)),
            profit=(a[:,2]>1.e-6).sum(),risk=(a[:,2]<-1.e-6).sum(),
            delta=(np.abs(a[:,1])>1.e-6).sum(),wins0=(a[:,5]>0).sum(),wins1=(a[:,6]>0).sum())
    return q


def dissect(db,replay,prior,fast,close,low):
    p=attribution(replay,prior,close,low,close)
    q=attribution(replay,fast,close,low,low)
    a=split(p,q,prior.nav[0])
    earlier=set()
    duplicate=set()
    for evt,x,y,size in q['hits']:
        if y.end<x.end:
            earlier.add(y.end+1)
            duplicate.update((t,db.sid[y.ix]) for t in range(y.end+1,x.end+1))
    tr=lambda b:{x.ix:x for x in b.trades if db.allowed[db.t[x.ix]]}
    before,after=tr(prior),tr(fast)
    bins=defaultdict(list)
    for i in sorted(before.keys()|after.keys()):
        x,_,_=replay.get(close,i,prior.last)
        y,_,_=replay.get(low,i,prior.last)
        c0=before[i].qty if i in before else 0
        c1=after[i].qty if i in after else 0
        p0=x.proceeds-x.cost
        p1=y.proceeds-y.cost
        dp=.5*(c0+c1)*(p1-p0)
        place=.5*(c1-c0)*(p0+p1)
        total=p1*c1-p0*c0
        assert abs(total-dp-place)<.0001
        data=(dp,place,total,c0*x.cost,c1*y.cost,p0*c0,p1*c1)
        group='both' if c0 and c1 else 'dropped' if c0 else 'added'
        bins[group].append(data)
        if not c0:
            key='again' if (y.day,db.sid[i])in duplicate else 'next' if y.day in earlier else 'later'
            bins[key].append(data)
        bins['all'].append(data)
    out=summary('all',bins['all'])
    assert abs(out['total']+(q['R']-p['R'])*1.e-6-a['diff'])<1.e-6
    if 'direct'in a:
        for k in ('direct','placement'):assert abs(a[k]-out[k])<1.e-6
    assert out['n']==a['n0']+a['n1']-a['both']
    out['earlier']=sum(y.end<x.end for _,x,y,_ in q['hits'])
    out['dates']=len(earlier)
    yield out
    for k in ('both','dropped','added','again','next','later'):yield summary(k,bins[k])
