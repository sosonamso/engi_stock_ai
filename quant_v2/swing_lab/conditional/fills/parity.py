"""A fairer capacity comparison. All conditions are short-sample diagnostics.
No post-window observation may authorize a buy. A missed piece of an order
earns zero. No budget recycling or same-session high used for a sale.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass,replace
import numpy as np
from ...data import FEE
from ...evaluate import emit
from ..orders import Bid,snap
from ..ledger import simulate
from .execution import plan,changes,source
from .micro import BASE,CONT,Window,supplies,tape,settle,order_size,net
from .replay import Partial
from .validation import dated,mark


@dataclass(frozen=True)
class Fill:
    cap:int
    status:str
    parts:tuple
    live:bool
    def resolve(self,cash):return settle(self.parts,order_size(self.cap,cash))


def rules():
    return dict(start=BASE,breakout=BASE,skip=BASE,sameCap=BASE,hold=replace(BASE,first_close=True),
                start1=replace(BASE,volume=.01),break1=replace(BASE,volume=.01),
                start10=replace(BASE,volume=.10),break10=replace(BASE,volume=.10),
                start15m=replace(BASE,duration=15),break15m=replace(BASE,duration=15),
                startDay=replace(BASE,duration=CONT),breakDay=replace(BASE,duration=CONT),
                start0=replace(BASE,volume=0.),break0=replace(BASE,volume=0.))


def initial(c,e,w,start=0,cap=None,enabled=True):
    if cap is None:cap=int(snap(c.base*1.05,c.board,True,'down'))
    if not enabled:return Fill(cap,'disabled',(),False)
    # Precommitted cancellation above ceiling. A missing opening print
    # cannot trigger a fill. Window still expires in clock minutes.
    if c.d.o[0]>cap:return Fill(cap,'gap',(),False)
    state,parts=supplies(c.d,replace(e,cap=cap),w,start)
    return Fill(cap,state,parts,True)


def decide(c,e,k,w):
    if k.startswith('start') or k in ('skip','sameCap'):
        return initial(c,e,w,int(k=='skip'),e.cap if k=='sameCap' else None)
    status,parts=tape(c.d,e,w)
    return Fill(e.cap,status,parts,e.trigger>=0)


def recent(d,e,t):
    """Information available strictly before t."""
    a=np.flatnonzero(d.at<t)
    if not len(a):return False,False
    return bool(d.o[0]<=e.cap and max(d.h[a])>=e.goal),bool(d.c[a[-1]]>=e.goal)


def pulse(cases,events,db,t):
    """Only compare days with all ten B candidates present. Rank is fixed
    the night before. Size uses standing reservations even for disabled rows."""
    per=defaultdict(dict)
    for c,e in zip(cases,events):
        day=int(db.t[c.ix])
        j=db.top[day].index(c.ix)
        per[day][j]=recent(c.d,e,t)
    names='all count touched held heldCount'.split()
    table={k:[] for k in names}
    for c,e in zip(cases,events):
        day=int(db.t[c.ix])
        j=db.top[day].index(c.ix)
        history=per[day]
        hit,kept=history[j]
        targets=[True,j<sum(y[0] for y in history.values()),hit,kept,j<sum(y[1] for y in history.values())]
        for name,v in zip(names,targets):
            table[name].append(initial(c,e,BASE,t,enabled=len(history)==10 and v))
    return {k+str(t):v for k,v in table.items()}


def funded(a,cases,actions):
    x=a.base
    mapped={c.ix:act for c,act in zip(cases,actions)}
    z=[mapped.get(ix) for ix in x.ix]
    parts=[v.parts if v else () for v in z]
    price=np.array([v[0].price if v else 0 for v in parts],float)
    cap=np.array([v.cap if v else x.cap[j] for j,v in enumerate(z)],float)
    mod=changes(x,price>0,price,True,False,price=np.zeros_like(price),cap=cap,reserve=cap*(1+FEE))
    return replace(source(a,mod),on_fill=Partial(parts))


def result(c,v,cash):
    q=v.resolve(cash)
    active=int(v.live)
    per=net(q.price,c.d.close)
    cost=q.spent*(1.+FEE)
    assert cost<=cash+.01
    assert q.qty<=q.ordered and (q.price<=v.cap+1.e-7)
    pieces=sum(z.qty if z.qty>0 else q.ordered for z in v.parts)
    available=sum(z.qty*z.price if z.qty>0 else cash for z in v.parts)
    return dict(enabled=active,n=1,fills=int(q.qty>0),partial=int(0<q.qty<q.ordered),
        full=int(q.qty==q.ordered and q.qty>0),avg=per,win=int(per>0),
        ev=per*q.share,ret=per*cost/cash,paid=q.price,capital=cost,
        portion=q.share,share=cost/cash,wanted=cash,capacity=available/1.e6,
        below=int(q.qty>0 and q.price<c.base*1.01),qty=q.qty,potential=pieces)


def report(db,cases,table):
    horizons=(1,2,3,5,10)
    marks={h:[mark(db,c,h) for c in cases] for h in horizons}
    for budget in (0,1,2,3,5,10,30):
        keys=list(table) if not budget else ['start','skip','breakout','hold','start15m','break15m','startDay','breakDay']
        seq={k:[result(c,order,budget*1.e6 if budget else c.budget)
                for c,order in zip(cases,table[k])] for k in keys}
        for k,rows in seq.items():
            total=Counter()
            for r in rows:total.update(r)
            stats={j:total[j] for j in ('n','enabled','fills','full','partial','below')}
            if total['fills']>=10:
                yes=[r for r in rows if r['enabled']]
                stats.update(share=100*total['share']/len(rows),net=total['ret']/len(rows),
                    filledEV=total['avg']/total['fills'],win=100*total['win']/total['fills'],
                    filledPortion=100*total['portion']/total['fills'],weighted=100*total['capital']/total['wanted'])
                if len(yes)>=10:
                    stats.update(atSignal=100*sum(r['portion'] for r in yes)/len(yes))
                    if k not in ('start0','break0'):
                        stats.update(capacity=np.percentile([r['capacity'] for r in yes],[10,25,50,75,90]))
            emit('rsEqual',mode=k,budget=budget,**stats)
        for h in horizons:
            ma=marks[h]
            valid=[j for j in range(len(ma)) if ma[j] is not None]
            if not valid:continue
            days=[cases[j].d.key for j in valid]
            u={}
            for k,rows in seq.items():
                r=[rows[j] for j in valid]
                paid=np.array([f['paid'] for f in r])
                mask=paid>0
                g=np.array([net(v,ma[j][0]) for j,v in zip(valid,paid)])
                part=np.array([f['share'] for f in r])
                dv=g*part
                u[k]=dv
                if mask.sum()<10:continue
                ref=('all'+k[-2:] if k.endswith('30') else 'all5' if k in ('all5','count5',
                    'touched5','held5','heldCount5') else 'start'+k[5:] if k in ('break1','break10',
                    'break15m','breakDay','break0') else 'start')
                gap=dv-u[ref]
                rec=dict(mode=k,budget=budget,hold=h,n=len(dv),filled=mask.sum(),ref=ref,
                    share=100*part.mean(),ev=dv.mean(),paidEV=g[mask].mean(),win=100*(g[mask]>0).mean(),
                    portionEV=(g*np.array([z['portion'] for z in r])).mean(),
                    broken=sum(ma[j][1] for j in valid),delta=gap.mean(),vsStart=(dv-u['start']).mean(),
                    paired=dated(gap,days),**dated(dv,days))
                if h==1:np.testing.assert_allclose(dv,[x['ret'] for x in r],atol=1.e-5)
                if k=='breakout':
                    base=seq['start']
                    prior=np.array([net(base[j]['paid'],ma[j][0]) for j in valid])
                    amounts=np.array([base[j]['share'] for j in valid])
                    matched=np.minimum(amounts,part)
                    direct=np.mean(matched*(g-prior))
                    extra=np.mean((part-matched)*g)
                    less=-np.mean((amounts-matched)*prior)
                    assert abs(direct+extra+less-gap.mean())<1.e-7
                    rec.update(matched=direct,extra=extra,less=less)
                emit('rsEqualPath',**rec)


def account(db,cases,table):
    a=plan(db,[r if db.allowed[t] else [] for t,r in enumerate(db.top)],'regular')
    start=min(db.t[c.ix] for c in cases)
    for size in (10,30,100,300):
        for k,actions in table.items():
            s=funded(a,cases,actions)
            r=simulate(db,[s],(start,db.days-1),capital=size*1.e6)
            m=r.metrics()
            u=s.on_fill.counts
            rec=dict(mode=k,size=size,orders=r.offered,n=m['n'],forced=m['end'],sessions=db.days-1-start,
                     complete=m['n']-m['end'],partial=u['partial'])
            if m['n']>=10:
                rec.update({key:m[key] for key in ('dd','total','win','avg','worst','exposure','target','stop','time')})
            emit('rsEqualBook',**rec)


def parity(db,book):
    cases=[c for c in book if 'pass' in c.flags]
    if len(cases)<10:return
    events=[c.signal(Bid('plus1')) for c in cases]
    table={k:[decide(c,e,k,w) for c,e in zip(cases,events)] for k,w in rules().items()}
    for when in (5,30):table.update(pulse(cases,events,db,when))
    report(db,cases,table)
    account(db,cases,table)
