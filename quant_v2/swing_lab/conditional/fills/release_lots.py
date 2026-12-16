"""Calendar controls and an account-wide pause after completed sales."""
from dataclasses import replace
import numpy as np
from .repeats import Watched

MODES={'base':('none',0),'stop1':('stop',1),'stop5':('stop',5),'time1':('time',1),
     'target1':('target',1),'all1':('all',1),'same':('stop',1)}


def fixed(active,hold=20):
    if hold<1:raise ValueError('period')
    # Hypothetical count including a failed bid. Independently of prices.
    s=np.zeros(len(active))
    release=-1
    for t,ok in enumerate(active):
        if ok and t>=release:
            s[t]=10
            release=t+hold
    return s


def classify(active,count,free,dates,start):
    # One potential order per free seat. If sizing has caused a shortfall
    # the attribution must be revised rather than silently allocating it.
    if not np.array_equal(free*active,count):raise ValueError('incomplete submission')
    bins=np.zeros((len(active),4),dtype=int)
    for q in dates:
        t=q.end-start
        if t<len(active) and active[t]:
            assert t>=0
            bins[t,{'target':0,'stop':1,'time':2}.get(q.reason,3)]+=1
    pending=count-bins.sum(1)
    if min(pending)<0:raise ValueError('sale timing')
    fresh=bins.sum(1)
    assert np.array_equal(pending+fresh,count)
    return dict(equal=active.astype(int),submitted=count,free=(count>0).astype(int),
                full=(active&(count==0)).astype(int),prior=pending,fresh=fresh,clock=fixed(active),
                target=bins[:,0],stop=bins[:,1],expiry=bins[:,2],other=bins[:,3])


class After:
    def __init__(self,db,source,mode):
        self.db=db
        self.s=source
        self.rule,self.wait=MODES[mode]
        self.same=mode=='same'
        self.loc={k:j for j,k in enumerate(source.ids)} if source else {}
        self.until={}
        self.days=set()
        self.count=0

    def note(self,k,q):
        if self.rule in ('all',q.reason):
            key=k if self.same else -1
            self.until[key]=q.end+self.wait

    def reject(self,t,k):
        return t<=self.until.get(k if self.same else -1,-1)

    def cap(self,i):
        day=self.db.t[i]+1
        if self.reject(day,self.db.sid[i]):
            self.days.add(day)
            self.count+=1
            return 0.
        return self.s.cap[self.loc[i]]

    def buy(self,order,db,t,bar):
        assert not self.reject(t,db.sid[order.ix])
        z=self.s.on_fill(order,db,t,bar)
        return Watched(z,self) if z is not None else None

    def source(self):
        return replace(self.s,on_fill=self.buy,cap=self.cap)


def blocked(trades,sids,key):
    """Independent retrospective check based only on exits before entry."""
    reason,wait=MODES[key]
    dates={}
    for q in trades:
        v=sids[q.ix] if key=='same' else -1
        if reason in ('all',q.reason):
            dates.setdefault(v,set()).update(range(q.end+1,q.end+wait+1))
    return [q for q in trades if q.day in dates.get(sids[q.ix] if key=='same' else -1,())]
