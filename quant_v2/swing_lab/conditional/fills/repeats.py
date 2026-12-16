"""Signals that return to the Top 10 and actual sales have separate clocks."""
from dataclasses import replace
from collections import Counter,defaultdict
import numpy as np
from ...evaluate import emit
from ...data import HOLD
from ...rebuild.validation import circular_sum
from ..ledger import simulate
from .hold_trials import selected,held_ids,paired

PAUSE=dict(stop5=('stop',5),stop1=('stop',1),stop20=('stop',20),
           target5=('target',5),expiry5=('time',5),loss5=('loss',5),
           all5=('all',5),all1=('all',1),review5=('review',5))
SIGNAL=('freshFirst','repeatFirst','onlyFresh','onlyRepeat','yesterday')


def history(db,s):
    prev={}
    unseen=999999
    distance=np.full(len(s.ids),unseen,dtype=np.int32)
    rank=np.zeros(len(s.ids),dtype=np.int32)
    stamp=-1
    for j,ix in enumerate(s.ids):
        k=db.sid[ix]
        t=db.t[ix]
        assert t>=stamp
        h=1 if t>stamp else h+1
        stamp=t
        if k in prev:
            distance[j]=t-prev[k]
            assert distance[j]>0
        prev[k]=t
        rank[j]=h
    assert (rank>0).all()
    return distance,rank


def priority(s,distance,mode):
    if mode not in SIGNAL:raise ValueError('unknown signal')
    def reorder(q):
        if mode=='yesterday':return [j for j in q if distance[j]==1]
        early=[j for j in q if distance[j]>5]
        late=[j for j in q if distance[j]<=5]
        if mode=='onlyRepeat':return late
        if mode=='onlyFresh':return early
        if mode=='repeatFirst':return late+early
        return early+late
    return replace(s,queue=[reorder(x) for x in s.queue])


class Watched:
    """Wrap an active lot, and only unlock the clock on an actual sale."""
    def __init__(self,lot,owner):
        self.base=lot
        self.owner=owner

    def __getattr__(self,k):return getattr(self.base,k)

    def update(self,t,last):
        z=self.base.update(t,last)
        if z is not None:
            assert z.end==t
            self.owner.note(self.base.k,z)
        return z


class Pause:
    """A separate instance is created for every B ledger."""
    def __init__(self,db,s,mode):
        self.db,self.s=db,s
        self.policy,self.delay=PAUSE[mode]
        self.record={}
        self.blocked=[]
        self.position={i:j for j,i in enumerate(s.ids)}
        assert len(self.position)==len(s.ids)

    def note(self,k,q):
        assert k==self.db.sid[q.ix]
        if self.policy=='all' or q.reason==self.policy or (self.policy=='loss' and q.pnl<0):
            self.record[k]=q.end

    def cap(self,ix):
        k=self.db.sid[ix]
        t=self.db.t[ix]+1
        if k in self.record:
            assert self.record[k]<t
            if t<=self.record[k]+self.delay:
                self.blocked.append(ix)
                return 0.
        return self.s.cap[self.position[ix]]

    def order(self,order,db,t,bar):
        return Watched(self.s.on_fill(order,db,t,bar),self)

    def source(self):return replace(self.s,cap=self.cap,on_fill=self.order)


def account(paths,arm,span,distance,mode):
    s=paths.order('drop' if mode in ('drop','review5') else 'standard')
    pause=None
    if mode in SIGNAL:s=priority(s,distance,mode)
    elif mode in PAUSE:
        pause=Pause(paths.db,s,mode)
        s=pause.source()
    elif mode not in ('standard','drop'):raise ValueError('unknown order')
    result=simulate(paths.db,[s]+([arm] if arm else []),span)
    assert result.checks['unresolved']==0
    if pause is not None:
        held={q.ix for q in result.trades}
        assert not any(i in held for i in pause.blocked)
        result.blocked=len(pause.blocked)
    else:result.blocked=0
    return result


def attribution(db,old,new):
    """Cash difference in cumulative percentage points, same horizon."""
    assert old.t0==new.t0 and old.last==new.last and old.nav[0]==new.nav[0]==1.e8
    def extract(r):
        p={v.ix:(v.proceeds-v.cost)/1.e6 for v in r.trades if db.allowed[db.t[v.ix]]}
        a=sum(v.proceeds-v.cost for v in r.trades if not db.allowed[db.t[v.ix]])/1.e6
        assert abs(sum(p.values())+a-(r.nav[-1]-1.e8)/1.e6)<1.e-6
        return p,a
    x,a=extract(old)
    y,b=extract(new)
    same=x.keys()&y.keys()
    dropped=x.keys()-y.keys()
    added=y.keys()-x.keys()
    removed=-sum(x[j] for j in dropped)
    extra=sum(y[j] for j in added)
    sized=sum(y[j]-x[j] for j in same)
    delta=(new.nav[-1]-old.nav[-1])/1.e6
    assert abs(removed+extra+sized+b-a-delta)<.000001
    q=dict(baseline=len(x),result=len(y),dropped=len(dropped),added=len(added),
           same=len(same),delta=delta)
    if len(dropped)>=10 and len(added)>=10 and len(same)>=10:
        q.update(removed=removed,extra=extra,sized=sized,recovery=b-a)
    return q


def recent(db,r):
    """Chronology of completed B positions, never requested quantities."""
    log=defaultdict(list)
    prior={}
    for q in sorted(r.trades,key=lambda z:z.day):
        if not db.allowed[db.t[q.ix]]:continue
        k=db.sid[q.ix]
        last=prior.get(k)
        if last:
            assert last.end<q.day
            gap=q.day-last.end
            if gap<=5:
                log['fast'].append(q)
                log[last.reason].append(q)
                if gap==1:log['next'].append(q)
                if last.pnl<0:log['loss'].append(q)
            else:log['other'].append(q)
        else:log['new'].append(q)
        prior[k]=q
    return log


def observed(db,book,meta):
    log=recent(db,book)
    assert sum(len(log[k]) for k in ('new','other','fast'))==len(held_ids(db,book))
    for k in ('new','other','fast','next','loss','stop','time','target','review','break'):
        q=log[k]
        stats=dict(n=len(q))
        if len(q)>=10:
            a=np.array([x.pnl for x in q])*100
            stats.update(names=len({db.sid[x.ix] for x in q}),dates=len({x.day for x in q}),
                      mean=a.mean(),win=100*(a>0).mean(),mid=np.median(a),
                      tail=np.quantile(a,.05),pnl=sum(x.proceeds-x.cost for x in q)/1.e6,
                      held=np.mean([x.end-x.day+1 for x in q]))
        emit('rsRebought',part=k,**meta,**stats)


def disjoint(records):
    """Admit the first eligible fill in each issue and wait until sale."""
    out=[]
    until={}
    for r in sorted(records,key=lambda r:r.origin):
        if r.origin<until.get(r.k,0):continue
        out.append(r)
        until[r.k]=r.baseline.end
    return out


def strata(paths,span,book,distance,meta):
    db=paths.db
    total=paths.maturity(span)
    names=held_ids(db,book)
    invested=[r for r in total if r.i in names]
    booked=disjoint(total)
    extra=[r for r in total if r.i not in names]
    # The prior close book, after any sale, is known. Admission comes
    # before fills, so an unused seat below can still be reserved by a
    # subsequently rejected, higher-ranked order. Give overlap priority.
    active=set()
    for v in book.trades:
        for t in range(v.day,v.end):
            active.add((t,db.sid[v.ix]))
    assert all((r.origin,r.k) not in active for r in invested)
    overlap=[r for r in extra if (r.origin,r.k) in active]
    waiting=[r for r in extra if (r.origin,r.k) not in active]
    assert len(total)==len(invested)+len(overlap)+len(waiting)
    virgin=[r for r in total if distance[r.j]>5]
    current=[r for r in invested if distance[r.j]>5]
    stocks=dict(offers=total,funded=invested,noOverlap=booked,unused=extra,occupied=overlap,queue=waiting,
       fresh=virgin,fundedFresh=current,repeat=[r for r in total if distance[r.j]<=5],
       fundedRepeat=[r for r in invested if distance[r.j]<=5])
    for k,seq in stocks.items():
        q=selected(paths,seq,'drop',span[1])
        emit('rsReAlert',**meta,pool=k,entries=len(seq),**paired(q,span,True))


def observations(paths,distance,rank):
    db=paths.db
    chosen=paths.s.ids
    vec=np.zeros((len(chosen),3))
    for r in paths.traces.values():
        y=r.baseline
        vec[r.j]=[1,100*y.pnl,100*(y.pnl>0)]
    return dict(t=db.t[chosen],stock=db.sid[chosen],days=distance,rank=rank,filled=vec[:,0].astype(bool),
                point=paths.mon.points[chosen],net=vec[:,1],win=vec[:,2])


def contrast(o,span,pool,match):
    first,last=span
    t=o['t'][pool]-first
    rank=o['rank'][pool]
    ids=o['days'][pool]<=5
    groups=(rank>3).astype(int)+(rank>7) if match else np.zeros(len(t),int)
    a=np.zeros((last-first+1,3,2,3))
    np.add.at(a,(t,groups,ids.astype(int)),np.column_stack((np.ones(len(t)),o['net'][pool],o['filled'][pool])))
    n=a[:,:,:,0]
    both=n.min(2)>0
    averages=a[:,:,:,1:]/np.where(n[:,:,:,None]>0,n[:,:,:,None],1)
    dif=averages[:,:,0]-averages[:,:,1]
    marks=(dif*both[:,:,None]).sum(1)/np.maximum(both.sum(1,keepdims=True),1)
    covered=both.any(1)
    stats=dict(pairs=both.sum(),dates=covered.sum(),offers=(n.sum(2)*both).sum())
    if covered.sum()>=10:
        stats.update(delta=marks[covered,0].mean(),fillDiff=100*marks[covered,1].mean())
        for b in (20,60):
            z=circular_sum(np.column_stack([covered,marks]),b,4000,789133+b)
            ok=z[:,0]>0
            if ok.mean()>.95:stats['ci'+str(b)]=np.percentile(z[ok,1]/z[ok,0],[2.5,97.5])
    return stats


def frequency(o,span,meta,ratings):
    first,last=span
    pool=(o['t']>=first)&(o['t']+HOLD<=last)
    d=o['days']
    groups=dict(all=pool,fresh=d>5,repeat=d<=5,yesterday=d==1,returning=(d<=5)&(d>=2),
               new20=d>20,recent20=(d<=20)&(d>=6))
    if ratings:
        for typ,condition in [('missing',o['point']<0),('low',(o['point']>=0)&(o['point']<50)),
                              ('middle',(o['point']>=50)&(o['point']<70)),('high',o['point']>=70)]:
            groups[typ]=condition
            groups[typ+'Fresh']=condition&(d>5)
            groups[typ+'Repeat']=condition&(d<=5)
    for k,q in groups.items():
        idx=pool&q
        ok=idx&o['filled']
        item=dict(offers=idx.sum(),n=ok.sum())
        if ok.sum()>=10:
            v=o['net'][ok]
            item.update(dates=len(np.unique(o['t'][idx])),names=len(np.unique(o['stock'][idx])),
                  per=o['net'][idx].mean(),avg=v.mean(),win=o['win'][ok].mean(),fill=100*ok.sum()/idx.sum(),
                  median=np.median(v),tail=np.quantile(v,.05),rank=o['rank'][idx].mean())
            if (v>0).sum()>=10 and (v<=0).sum()>=10:
                item.update(gain=v[v>0].mean(),loss=-v[v<=0].mean())
        emit('rsReSignal',**meta,part=k,**item)
    for match in (False,True):
        emit('rsRePair',**meta,match='band' if match else 'day',**contrast(o,span,pool,match))
