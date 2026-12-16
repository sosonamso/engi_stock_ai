"""Prior routing choices and two execution engines with actual expiry blocks."""
from dataclasses import replace,fields
from types import SimpleNamespace
import math
import numpy as np
from ...data import HOLD
from ..ledger import simulate,metrics
from .hold_trials import tables,Open,open_lot
from .repeats import Pause
from .recovery_zone import state
from .deployment import capacity
from .liquidity import route
from .execution import rise,source
from .fast import prepare

WINDOWS={'default':(0,0,0),'equal':(5,5,5),'auction':(0,5,0),'reverse':(5,0,0)}
ORDER=('standard','expiry5','touch','touchWait','zoneOpen','zoneWait','liquidOpen','liquidWait','unionOpen','unionWait')
WATCH=('standard','touch','liquidOpen','zoneWait','unionWait')
MATCH=[(k,'standard') for k in ORDER[1:]]+[
       ('zoneWait','touch'),('zoneWait','liquidOpen'),('zoneWait','zoneOpen'),('zoneWait','touchWait'),
       ('unionWait','liquidOpen'),('unionWait','zoneWait'),('unionWait','liquidWait'),
       ('liquidWait','liquidOpen'),('expiry5','touch'),('touchWait','touch')]
PAUSED={'expiry5','touchWait','zoneWait','liquidWait','unionWait'}


def pair(op,live,flag):
    assert np.array_equal(op.ids,live.ids)
    assert flag.dtype==bool and flag.shape==op.ids.shape
    x,y=op.y.start,live.y.start
    v={q.name:np.where(flag,getattr(x,q.name),getattr(y,q.name)) for q in fields(x)
       if isinstance(getattr(x,q.name),np.ndarray)}
    z=replace(x,**v)
    def start(order,db,t,bar):
        s=op if flag[order.j] else live
        return s.on_fill(order,db,t,bar)
    queue=[[j for j in row if flag[j] or y.price[j]<=y.cap[j]] for row in op.queue]
    return replace(op,queue=queue,y=SimpleNamespace(start=z),on_fill=start)


def modes(a,full=False):
    db=a.db
    base=tables(a)
    op=base['B']
    live=base['touch']
    if full:live=replace(source(a,rise(a,style='full')),on_fill=Open(False))
    low=state(db)[db.t[a.ix]]
    liquid=route(a,100)
    result={}
    for z,flag in enumerate((np.ones(len(a.ix),bool),np.zeros(len(a.ix),bool),low,liquid,low|liquid)):
        s=op if z==0 else live if z==1 else pair(op,live,flag)
        for key in ORDER[2*z:2*z+2]:result[key]=(s,flag)
    return result


class CapacityView:
    """Change only the prior participation input read during cash reservation."""
    def __init__(self,x,weights):
        self.x=x
        self.weights=weights

    def __getitem__(self,ix):
        i,j=ix
        assert j==44 and np.isscalar(i)
        scale=self.weights.get(i,1.)
        if scale==1.:return self.x[ix]
        return math.log1p(math.expm1(self.x[ix])*scale)


class Market:
    def __init__(self,db,weights):
        self.db=db
        self.x=CapacityView(db.x,weights)

    def __getattr__(self,k):return getattr(self.db,k)


def account(db,specs,arm,key,span,volume='default',capital=1.e8,mature=False):
    s,flag=specs[key]
    if mature:
        def trim(u,n):
            return replace(u,queue=[row if t+n<=span[1] else [] for t,row in enumerate(u.queue)])
        s=trim(s,HOLD)
        arm=trim(arm,10)
    clock=Pause(db,s,'expiry5') if key in PAUSED else None
    if clock is not None:s=clock.source()
    a,b,c=[capacity(n) for n in WINDOWS[volume]]
    market=db
    if a!=b:
        scale={i:(a if z else b)/c for i,z in zip(s.ids,flag)}
        market=Market(db,scale)
    r=simulate(market,[s,arm],span,capital=capital,participation=c)
    assert r.checks['unresolved']==0
    r.rejected=len(clock.blocked) if clock else 0
    return r


def account_stats(db,r,specs,key,full=False):
    s,flag=specs[key]
    op={k for k in s.ids[flag]}
    z=metrics(db,r,full)
    return dict(blocked=r.rejected,open=sum(v.ix in op for v in r.trades),
            expiry=sum(v.reason=='time' and db.allowed[db.t[v.ix]] for v in r.trades),**z)


def expiry(db,s,j,end):
    """Only actual time liquidations can impose an exclusion."""
    lot=open_lot(db,s,j)
    for t in range(lot.t,end+1):
        v=lot.update(t,t==end)
        if v:return v.reason=='time'
    raise ValueError('position')


def prepared(db,specs,arm,key,span):
    s,flag=specs[key]
    book=prepare(db,s,arm,span[1],span[0])
    blocked=key in PAUSED
    ready=set()
    if blocked:
        for is_b,_,row in book:
            if not is_b:continue
            for q in row:
                if len(q.marks)>=HOLD and expiry(db,s,q.j,span[1]):ready.add(q.j)
    return book,flag,ready


def limits(parts,volume):
    book,flag,ready=parts
    ratios=[capacity(k)/.005 for k in WINDOWS[volume]]
    out=[]
    for enabled,daily,row in book:
        mask=[]
        for q in row:
            pos=int(not flag[q.j]) if enabled else 2
            mask.append((q.k,q.per,q.cap,q.liquidity*ratios[pos],q.cost,q.marks,enabled and q.j in ready))
        out.append((enabled,daily,mask))
    return out


def fresh(data,first,last,capital=1.e8):
    """Independent, marked cash ledger, no parts or multiple orders per day."""
    equity=free=float(capital)
    owned={}
    cooldown={}
    nav=[equity,equity]
    blocked=0
    for day in range(first+1,last+1):
        n=10-len(owned)
        enabled,daily,row=data[day-1]
        if n and row:
            cash=free
            budget=cash/n
            room=min(n,daily)
            for k,per,cap,liquidity,cost,marks,pause in row:
                if k in owned:continue
                if enabled and k in cooldown and day<=cooldown[k]:
                    blocked+=1
                    continue
                count=math.floor(min(budget,cash,equity*cap,liquidity)/per)
                if not count:continue
                cash-=count*per
                room-=1
                if cost:
                    free-=cost*count
                    owned[k]=(day,count,marks,pause)
                if not room:break
        active=0.
        closed=[]
        for k,(start,count,marks,pause) in owned.items():
            i=day-start
            if i==len(marks)-1:
                free+=marks[i]*count
                if pause:cooldown[k]=day+5
                closed.append(k)
            else:active+=marks[i]*count
        for k in closed:del owned[k]
        assert free>=-.01 and len(owned)<=10
        equity=free+active
        nav.append(equity)
    assert len(nav)==last-first+2
    return np.asarray(nav),blocked
