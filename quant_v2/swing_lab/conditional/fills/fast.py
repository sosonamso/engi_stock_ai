"""Independent execution engine for many no-replacement placebo runs.

Precompute outcomes of one share. Limited to mutually exclusive, one-day
order sources and linear, full-quantity liquidations. Do NOT use for
scaled exits, volume-limited partial fills, or more than one source per day.
"""
from dataclasses import dataclass
from datetime import date
import math
import numpy as np
from ...data import C,O,RAW,FEE
from ..ledger import Order,Position,simulate


@dataclass(frozen=True,slots=True)
class Instruction:
    k:int
    j:int
    per:float
    cap:float
    liquidity:float
    cost:float
    marks:tuple


def ticket(db,s,j,last):
    i=s.ids[j]
    t=int(db.t[i])
    k=int(db.sid[i])
    cap=s.cap if np.ndim(s.cap)==0 else s.cap[j]
    limit=math.expm1(db.x[i,44])*.005
    if s.at_open(j):
        q=db.tape[db.lut[t,k]]
        per=q[C]*(1.+s.classic.ceiling)*q[RAW]/q[O]*(1.+s.classic.costs.slip)*(1.+FEE)
    else:
        assert s.y.start.wait==1
        per=s.y.start.reserve[j]
    item=Order(s,j,i,1,per,t+1).activate(db,t+1)
    cost=0.
    marks=[]
    if item is not None:
        cost=item.cost
        assert 0<cost<=per+.00001
        special=isinstance(item,Position)
        if not special:assert item.rule.levels[-1][1]==1. and len(item.rule.levels)==1
        for d in range(t+1,last+1):
            sale=item.update(db,d,d==last) if special else item.update(d,d==last)
            if sale:
                marks.append(float(sale.proceeds))
                break
            marks.append(float(item.value if special else item.raw*item.left*item.mark))
        assert sale
    return Instruction(k,int(j),float(per),float(cap),float(limit),float(cost),tuple(marks))


def prepare(db,s,arm,end,begin):
    """All opportunities enter with their original priority, even skips."""
    out=[]
    for t in range(end):
        if t<begin or not (s.queue[t] or arm.queue[t]):out.append((False,0,()));continue
        is_b=bool(s.queue[t])
        assert not (is_b and arm.queue[t])
        local=s if is_b else arm
        assert local.seats==10 and local.size==0 and not callable(local.cap)
        seq=[ticket(db,local,j,end) for j in local.queue[t]]
        out.append((is_b,local.daily,seq))
    return out


def play(instructions,start,mask=None,capital=1.e8,slots=10,stop=None):
    # stop < len(instructions) leaves positions marked to market only.
    end=len(instructions) if stop is None else stop
    if not 0<=start<=end<=len(instructions):raise ValueError('interval')
    free_cash=equity=peak=float(capital)
    series=[equity]
    draw=exposure=0.
    held={}
    n=nb=nr=offered=won=0
    for t in range(start,end+1):
        if t>start and len(held)<slots:
            is_b,daily,queue=instructions[t-1]
            if queue:
                room=slots-len(held)
                budget=free_cash/room
                available=free_cash
                left=min(room,daily)
                for q in queue:
                    if q.k in held:continue
                    size=min(q.cap*equity,budget,available,q.liquidity)
                    qty=int(size/q.per)
                    if not qty:continue
                    available-=qty*q.per
                    left-=1
                    if is_b:offered+=1
                    if q.cost and (not is_b or mask is None or mask[q.j]):
                        held[q.k]=(qty,t,q.marks)
                        free_cash-=qty*q.cost
                        n+=1
                        if is_b:nb+=1
                        else:nr+=1
                        won+=int(q.marks[-1]>q.cost)
                    if not left:break
        if free_cash<-.01 or len(held)>slots:raise ValueError('budget')
        exposure+=1-free_cash/equity
        remaining=0.
        drop=[]
        for k,(qty,first,marks) in held.items():
            age=t-first
            if age==len(marks)-1:
                free_cash+=qty*marks[-1]
                drop.append(k)
            else:remaining+=qty*marks[age]
        for k in drop:del held[k]
        equity=free_cash+remaining
        peak=max(peak,equity)
        draw=min(draw,equity/peak-1.)
        series.append(equity)
    if end==len(instructions):assert not held
    assert len(series)==end-start+2
    return dict(nav=series,n=n,b=nb,r=nr,dd=100*draw,win=100*won/max(1,n) if not held else None,
                exposure=100*exposure/(len(series)-1),offered=offered,total=100*(equity/capital-1.))


def verify(db,s,arm,span,book,mask=None):
    from dataclasses import replace
    if mask is not None:
        x=s.y.start
        shifted=replace(x,day=np.where(mask,x.day,-1))
        from types import SimpleNamespace
        test=replace(s,y=SimpleNamespace(start=shifted))
    else:test=s
    normal=simulate(db,[test,arm],span)
    res=play(book,span[0],mask)
    delta=np.abs(normal.nav-res['nav'])
    assert len(normal.trades)==res['n'] and normal.checks['counts'].get('B',0)==res['b']
    np.testing.assert_allclose(normal.nav,res['nav'],rtol=1.e-10,atol=.01)
    assert abs(normal.exposure.mean()*100-res['exposure'])<1.e-7
    return delta.max()


def years(db,span):
    return (date.fromisoformat(db.dates[span[1]])-date.fromisoformat(db.dates[span[0]])).days/365.25
