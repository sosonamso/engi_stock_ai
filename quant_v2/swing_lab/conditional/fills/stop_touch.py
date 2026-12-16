"""Closing-time low alerts. No action is possible until the next valid open."""
from dataclasses import dataclass,replace
from collections import defaultdict
import numpy as np

from ...data import RAW,O,L,FEE
from ...account import Lot,BASE
from ...rebuild.validation import circular_sum
from ..ledger import Order

MODES=('atrClose','atrLow','fixedClose','fixedLow')
PAIRS=(('atrLow','atrClose'),('fixedLow','fixedClose'),
       ('fixedClose','atrClose'),('fixedLow','atrLow'),
       ('fixedLow','atrClose'),('fixedClose','atrLow'))


@dataclass(frozen=True)
class Hit:
    t:int
    age:int
    price:float
    low:float
    back:bool
    close_net:float


class Stop(Lot):
    event=None
    collision=False

    def use_low(self,t):
        return not (t==self.t and self.late)

    def exit_condition(self,t,price,age):
        if price<=self.stop+1.e-10:return 'stop'
        if self.use_low(t):
            low=self.db.tape[self.db.lut[t,self.k],L]/self.basis
            if low<=self.stop+1.e-10:
                if self.event is None:
                    q=self.qty*self.raw*price/self.cost-1.
                    self.event=Hit(t,age,price,low,q>=0.,q)
                if self.on_low:return 'stop'
        return ''

    def update(self,t,last):
        # The parent handles locked quotes, gap priority, targets and expiry.
        trade=super().update(t,last)
        if trade is not None and trade.reason=='target' and self.use_low(t):
            bar=self.db.tape[self.db.lut[t,self.k]]
            self.collision=bool(bar[O]/self.basis<1.15-1.e-10 and bar[L]/self.basis<=self.stop+1.e-10)
        return trade


@dataclass(frozen=True)
class Policy:
    at_open:bool
    rule:str
    def __call__(self,order,db,t,bar):
        if self.rule not in MODES:raise ValueError('unknown rule')
        s=order.source
        x=s.y.start
        j=order.j
        row=bar.copy()
        if not self.at_open:row[RAW],row[O]=x.raw[j],x.raw[j]/x.ratio[j]
        lot=Stop(db,order.ix,t,row,order.qty,BASE,s.classic.costs)
        lot.cost=order.qty*x.raw[j]*(1.+FEE)
        lot.late=not self.at_open
        if self.rule.startswith('fixed'):lot.stop=.93
        lot.on_low=self.rule.endswith('Low')
        return lot


def templates(source,entry):
    if entry not in ('B','touch'):raise ValueError('entry')
    return {k:replace(source,on_fill=Policy(entry=='B',k))for k in MODES}


class Replay:
    """Only unit results are cached; counterpart repricing never affects cash decisions."""
    def __init__(self,db,arms):
        self.db,self.arms=db,arms
        ids=arms[MODES[0]].ids
        self.loc={i:j for j,i in enumerate(ids)}
        if len(self.loc)!=len(ids):raise ValueError('duplicate offer')
        self.cache={}

    def get(self,key,i,last):
        if (key,i,last) not in self.cache:
            db,s,j=self.db,self.arms[key],self.loc[i]
            day=db.t[i]+1
            lot=Order(s,j,i,1,s.y.start.reserve[j],day).activate(db,day)
            if lot is None:raise ValueError('fill changed')
            for t in range(day,last+1):
                sale=lot.update(t,t==last)
                if sale is not None:
                    self.cache[key,i,last]=(sale,lot.event,lot.collision)
                    break
            else:raise ValueError('unsettled lot')
        return self.cache[key,i,last]


def attribution(replay,book,close,low,actual):
    if actual not in (close,low):raise ValueError('geometry')
    left=right=r2=0.
    hits=[]
    origin=set()
    ambiguous=0
    for v in book.trades:
        if not replay.db.allowed[replay.db.t[v.ix]]:
            r2+=v.proceeds-v.cost
            continue
        if v.ix in origin:raise ValueError('duplicate order')
        origin.add(v.ix)
        x,event,both=replay.get(close,v.ix,book.last)
        y,event2,_=replay.get(low,v.ix,book.last)
        if event!=event2:raise ValueError('first signal changed')
        q=x if actual==close else y
        assert q.day==v.day and q.end==v.end and q.reason==v.reason
        assert abs(x.cost-y.cost)<1.e-8 and abs(v.cost-v.qty*q.cost)<.01
        assert abs(v.proceeds-v.qty*q.proceeds)<.01
        left+=(x.proceeds-x.cost)*v.qty
        right+=(y.proceeds-y.cost)*v.qty
        ambiguous+=int(both)
        if event:
            assert max(x.day,y.day)<=event.t<y.end<=x.end and y.reason in ('stop','break')
            hits.append((event,x,y,v.cost))
        else:
            assert y.reason==x.reason and y.end==x.end and abs(y.pnl-x.pnl)<1.e-9
    check=left if actual==close else right
    assert abs(book.nav[-1]-book.nav[0]-r2-check)<.1
    assert abs(sum((y.pnl-x.pnl)*size for evt,x,y,size in hits)-(right-left))<.1
    return dict(old=left,changed=right,R=r2,hits=hits,keys=origin,collisions=ambiguous)


def split(a,b,capital):
    mult=100./capital
    direct=.5*((a['changed']-a['old'])+(b['changed']-b['old']))
    placement=.5*((b['old']-a['old'])+(b['changed']-a['changed']))
    other=b['R']-a['R']
    diff=b['R']+b['changed']-a['R']-a['old']
    assert abs(diff-direct-placement-other)<.1
    m=len(a['keys']&b['keys'])
    out=dict(n0=len(a['keys']),n1=len(b['keys']),both=m,
        hits0=len(a['hits']),hits1=len(b['hits']),ambiguous0=a['collisions'],diff=diff*mult)
    if min(len(a['hits']),len(b['hits']))>=10:
        out.update(direct=mult*direct,placement=mult*placement,other=mult*other,
            prior=mult*(a['changed']-a['old']),after=mult*(b['changed']-b['old']))
    return out


def summaries(events,span,reps=4000):
    parts=defaultdict(list)
    for e,x,y,v in events:
        parts['all'].append((e,x,y,v))
        parts['green'if e.back else 'under'].append((e,x,y,v))
        parts['first'if e.age==1 else 'later'].append((e,x,y,v))
        why='target' if x.reason=='target'else 'stop'if x.reason=='stop'else 'other'
        parts[why].append((e,x,y,v))
    for key in ('all','green','under','first','later','stop','target','other'):
        part=parts[key]
        n=len(part)
        q=dict(segment=key,n=n)
        if n>=10:
            hold=np.array([100*x.pnl for e,x,y,v in part])
            sell=np.array([100*y.pnl for e,x,y,v in part])
            amount=np.array([v for e,x,y,v in part])
            day=np.array([e.t for e,x,y,v in part])
            q.update(dates=len(set(day)),hold=hold.mean(),sell=sell.mean(),diff=(sell-hold).mean(),
              winHold=100*np.mean(hold>0),winSell=100*np.mean(sell>0),
              better=100*np.mean(sell>hold+1.e-8),worse=100*np.mean(sell<hold-1.e-8),
              signal=100*np.mean([e.close_net for e,x,y,v in part]),
              gap=100*np.mean([y.pnl-e.close_net for e,x,y,v in part]),
              age=np.mean([e.age for e,x,y,v in part]),
              freed=np.mean([x.end-y.end for e,x,y,v in part]),
              earlier=sum(x.end>y.end for e,x,y,v in part),
              late=sum(y.end>e.t+1 for e,x,y,v in part),
              avoid=np.maximum(sell-hold,0.).mean(),lost=np.minimum(sell-hold,0.).mean(),
              total=amount@(sell-hold)/1.e8)
            if key=='all' and len(set(day))>=10 and span[1]-span[0]>=60:
                daily=np.zeros((span[1]-span[0]+1,2))
                np.add.at(daily,day-span[0],np.column_stack([sell-hold,np.ones(n)]))
                v=circular_sum(daily,60,reps,20261217+n)
                ok=v[:,1]>0
                if ok.sum()>=.9*reps:
                    q.update(interval=np.percentile(v[ok,0]/v[ok,1],[2.5,97.5]),
                             block=60,draws=reps,valid=ok.sum())
        yield q
