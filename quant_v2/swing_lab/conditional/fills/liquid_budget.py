"""Pre-open limits on incremental capital only. Independent unit-mark ledger."""
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
from ...data import L,SEG
from ..outcome import TIME
from .liquid_credit import summary
from .fast import prepare,years
from .scoreguard import book
from .liquid_scores import offer


@dataclass(frozen=True)
class Limit:
    weight:float=.10
    gross:float=1.
    slots:int=10
    daily:int=2
    risk:float=0.


MENU={
 'base':Limit(0.),'full':Limit(),'half':Limit(.05),'quarter':Limit(.025),
 'middle':Limit(.075),'gross10':Limit(gross=.10),'gross20':Limit(gross=.20),
 'gross30':Limit(gross=.30),'pair':Limit(.05,.10),'four':Limit(.05,.20),
 'oneOrder':Limit(daily=1),'oneLot':Limit(slots=1),'twoLots':Limit(slots=2),
 'threeLots':Limit(slots=3),'atr':Limit(risk=.005),'atrPool':Limit(gross=.20,risk=.005),
 'middleLimit':Limit(.075,.15)}
BRIEF=('base','full','half','quarter','pair','four','gross20','atrPool','middleLimit')
REFERENCE=('base','full','half','middle')
ROUTES={'base':'base','full':'liquid','half':'small','middle':'middle'}


def prepare_book(z,b,q,span):
    db=z.db
    a,last=span
    agenda=prepare(db,b,q.src,last,a)
    return SimpleNamespace(z=z,b=b,q=q,span=span,agenda=agenda,duration=years(db,span))


def eligible(budget,equity,risk,gross,slots,daily):
    if slots>=budget.slots or daily>=budget.daily:return 0.
    cap=budget.weight
    if budget.risk:cap=min(cap,budget.risk/risk)
    return max(0.,min(equity*cap,equity*budget.gross-gross))


def run(s,policy,capital=1.e8):
    """Debit reservations in order. Only then check opening fills.
    Previous close marks of occupied supplemental slots count against the
    gross budget; cash committed to missed orders is not recycled that day.
    """
    a,last=s.span
    db=s.z.db
    cash=equity=float(capital)
    nav=[equity]
    held={}
    cooldown={}
    pause=getattr(s,'pause',())
    closed=[]
    records=[]
    exposure=0.
    n=placed=active=0
    extra=0.
    bytype=np.zeros(3,int)
    qty_check=[]
    y=s.q.src.y
    x=y.start
    commitment=0.
    for day in range(a,last+1):
        enabled,limit,items=s.agenda[day-1] if day>a else (False,0,())
        capacity=10-len(held)
        extra_seats=sum(v[3]==2 for v in held.values())
        room=extra_seats
        daily=0
        gross=extra
        if items and capacity>0:
            free=cash
            per=cash/capacity
            allowance=min(limit,capacity)
            batch=[]
            for q in items:
                if q.k in held:continue
                if enabled and day<=cooldown.get(q.k,-1):continue
                k=0 if enabled else 2 if s.q.extra[q.j] else 1
                max_cash=min(free,per,equity*q.cap,q.liquidity)
                if k==2:
                    risk=db.stops[x.ix[q.j]]
                    max_cash=min(max_cash,eligible(policy,equity,risk,gross,room,daily))
                quantity=int(max_cash/q.per)
                if not quantity:continue
                amt=quantity*q.per
                free-=amt
                if k==2:
                    gross+=amt
                    daily+=1
                    room+=1
                    placed+=1
                    assert gross<=equity*policy.gross+.001
                batch.append((q,quantity,k,daily))
                allowance-=1
                if not allowance:break
            assert free>=-.01 and daily<=2 and len(batch)<=capacity
            commitment=max(commitment,(gross-extra)/equity)
            for q,quantity,k,sequence in batch:
                key=s.b.ids[q.j] if k==0 else x.ix[q.j]
                qty_check.append((key,quantity))
                assert q.k not in held
                if q.cost:
                    cash-=quantity*q.cost
                    assert cash>=-.01
                    held[q.k]=(q,quantity,day,k,sequence)
                    n+=1
                    bytype[k]+=1
        exposure+=1.-cash/equity
        value=extra=shock=0.
        exiting=[]
        for name,(q,quantity,start,k,sequence) in held.items():
            age=day-start
            income=age==len(q.marks)-1
            price=q.marks[age]
            if k==2:
                # No intraday low after an opening liquidation.
                j=q.j
                if not income or y.reason[j]==TIME or (day==last and y.end[j]>day) or y.end[j]<0:
                    bar=db.tape[db.lut[day,name]]
                    if bar[SEG]==x.seg[j]:
                        adverse=bar[L]*x.ratio[j]
                        shock+=quantity*max(0.,price-adverse)
                if income:
                    closed.append((100*(price/q.cost-1),quantity*(price-q.cost),sequence,start,day))
                else:extra+=quantity*price
            if income:
                if k==0 and q.j in pause:cooldown[name]=day+5
                cash+=quantity*price
                exiting.append(name)
            else:value+=quantity*price
        for k in exiting:del held[k]
        equity=cash+value
        assert len(held)<=10 and equity>0 and extra<=equity+.01
        active+=int(extra>0.)
        nav.append(equity)
        records.append((extra,shock,sum(v[3]==2 for v in held.values())))
    assert not held and len(closed)==bytype[2]
    nav=np.asarray(nav)
    pos,shock,seats=np.asarray(records).T
    pos=np.r_[0.,pos]
    gross=pos/nav
    peak=np.maximum.accumulate(nav)
    dd=100*(nav/peak-1)
    stress=(nav-np.r_[0.,shock])/peak
    assert np.all(stress>=-1.e-8) and np.all(stress<=1.+dd/100+1.e-8)
    ret=nav[1:]/nav[:-1]-1
    active_mass=gross[gross>0]
    parts=dict(n=n,b=bytype[0],r=bytype[1],extra=len(closed),submitted=placed,dates=active,
          total=100*(nav[-1]/capital-1),cagr=100*((nav[-1]/capital)**(1./s.duration)-1),
          dd=dd.min(),day=100*ret.min(),exposure=100*exposure/(last-a+1),
          tail=100*np.sort(ret)[:int(np.ceil(.05*len(ret)))].mean(),
          additional=100*gross.mean(),peak=100*gross.max(),peakSeats=seats.max(),above=(gross>policy.gross+1.e-8).sum(),
          conditional=100*active_mass.mean() if len(active_mass) else 0.,
          reserve=100*commitment,atLow=100*(stress.min()-1),intraday=100*(np.r_[0.,shock]/nav).max())
    for jump in (10,20,30):
        parts['shock'+str(jump)]=100*((nav-pos*(jump/100))/peak-1).min()
    if len(closed)>=10:
        v,won,order,t0,t1=np.asarray(closed).T
        parts.update(trade=summary(v),profit=100*won.sum()/capital,days=np.mean(t1-t0+1),
               first=summary(v[order==1]),second=summary(v[order==2]))
    return SimpleNamespace(nav=nav,stats=parts,orders=qty_check)


def verify(s,r,tag,method,floor):
    """Match the original ledger's quantities, including all submitted misses."""
    z=s.z
    key=ROUTES[method]
    flag=z.mask[floor] if key!='base' else None
    q=offer(z,key,tag,supplement=flag)
    expected=book(z,s.b,q,s.span)
    error=np.abs(r.nav-expected.nav).max()
    assert [(v[1],v[2]) for v in expected.journal]==r.orders
    assert error<.01
    return error
