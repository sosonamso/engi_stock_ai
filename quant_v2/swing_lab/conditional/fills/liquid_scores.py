"""Reproducible order and exit definitions for the liquid high-score stress test."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ...data import O,C,H,L,SEG,RAW,VOL,FEE
from ...evaluate import emit
from ..observations import extra
from ..orders import execute,Bid
from ..outcome import play,RECOVER,TIME,STOP,BREAK
from ..breadth import NORMAL,HARD,market
from ..ledger import feed
from ..statistics import period
from .score_tape import DATES
from .score_admit import ranked,combine,queued
from .execution import rise

DETAIL=('base','high','liquid','p80','p85','p95','only90','no94','only94','oneBn','twoBn','fiveBn',
        'tenBn','previous','approx','approxOrder','kospi','kosdaq','rank','volume5','volume20',
        'priorRank','oneSeat','small','middle','twoCap','oneCap','breakout','lag','d1','d2','d5','d10',
        'cut4','cut6','cut8','defer','profit8','profit15','closeBelow','trueCross','r2Absent')
CORE=('base','high','liquid','p85','p95','only90','no94','only94','twoBn','fiveBn',
      'previous','approx','approxOrder','rank','volume20','small','oneSeat','twoCap','breakout','lag',
      'd1','d2','d5','d10','cut4','cut6','cut8','defer','profit8','closeBelow','trueCross')
BRIEF=('base','high','liquid','no94','previous','approx','small','d5','cut4','defer')
LIMIT={'twoCap':.02,'oneCap':.01}
TAKE={'d1':1,'d2':2,'d5':5,'d10':10}
CUT={'cut4':.04,'cut6':.06,'cut8':.08}
PROFIT={'profit8':.08,'profit15':.15}
MAIN='liquid'


def flagset(db,mon,f,first=2022,points=None):
    """No value on a missing amount. Independent check of the amount definition."""
    i=np.flatnonzero(db.year[db.t]>=first)
    t=db.t[i]
    pt=mon.points[i] if points is None else points[i]
    z=market(db,f,f.rsi5)
    off=~db.allowed[t]
    q=f.only[i]&f.rsi5[i]&off&(z.rate[t]>=.10)
    high=(pt>=90)&off
    base=f.only[i]
    liquid=high&base
    info=extra(db)
    days=np.flatnonzero((pt>=80)&off)
    j=i[days]
    ids=db.lut[db.t[j,None]+np.arange(-20,1),db.sid[j,None]]
    money=info[ids,0]
    strict=(money>0).all(1)
    check=strict&(np.median(money[:,1:],axis=1)>=3.e9)
    assert np.all(check[f.good[j]]==base[days][f.good[j]])
    np.testing.assert_array_equal(f.value[j[f.good[j]]],money[f.good[j],-1])
    proxy=db.tape[ids[:,1:],C]*db.tape[ids[:,1:],VOL]
    approx=np.zeros(len(i),bool)
    approx[days]=f.good[j]&(np.median(proxy,axis=1)>=3.e9)
    def series(v):
        a=np.zeros(len(i))
        a[days]=v
        return a
    order=dict(rank=-mon.rank[i].astype(float),volume5=series(np.median(money[:,-5:],axis=1)),
        volume20=f.turn[i],priorRank=series(money[:,-2]),approxOrder=series(proxy[:,-1]))
    wide=high&f.good[i]&f.valid[i]
    mask=dict(base=np.zeros(len(t),bool),high=high,liquid=liquid,
        p80=off&base&(pt>=80),p85=off&base&(pt>=85),p95=liquid&(pt>=95),only90=liquid&(pt<95),
        no94=liquid&(pt!=94),only94=liquid&(pt==94),
        previous=high&f.previous[i],approx=high&approx,approxOrder=high&approx,
        kospi=liquid&(f.board[i]==0),kosdaq=liquid&(f.board[i]==1),closeBelow=liquid&~f.ma5[i],
        r2Absent=liquid&(z.rate[t]<.10))
    for key,n in [('oneBn',1),('twoBn',2),('fiveBn',5),('tenBn',10)]:
        mask[key]=wide&(f.turn[i]>=n*1e9)
    assert all(not np.any(~off&a) for a in mask.values())
    return SimpleNamespace(db=db,mon=mon,f=f,i=i,t=t,v=z,points=pt,orig=q,order=f.value[i],orders=order,
        mask=mask,high=high,liquid=liquid,spans={p:period(db,w) for p,w in DATES.items()})


def delayed(db,x,cost):
    """Reserve a day longer. Never re-anchor the T price limit."""
    d=x.t+2
    safe=d<db.days
    q=db.tape[db.lut[np.minimum(d,db.days-1),x.sid]]
    one=db.tape[db.lut[np.minimum(x.t+1,db.days-1),x.sid]]
    paid=q[:,RAW]*(1+cost)
    ok=safe&(q[:,SEG]==x.seg)&(one[:,SEG]==x.seg)&(q[:,H]>q[:,L])&(paid<=x.cap)&(paid>0)
    for bar in (q,one):
        ok&=np.isclose(bar[:,RAW],bar[:,O]*x.ratio,rtol=1.e-6,atol=0.)
    return replace(x,day=np.where(ok,d,-1),raw=np.where(ok,paid,0.),
        closed=d,wait=2,cancel=np.where(ok,'','delay').astype('U12'))


def exit_at_mean(db,x,rule,lag=1,cross=False):
    """Independent daily check. Count a qualifying close before any later open.
    The ordinary rule includes being above the average on the first close.
    """
    if lag not in (1,2):raise ValueError('delayed sale')
    y=play(db,x,rule)
    for j in np.flatnonzero(x.fill):
        start=x.day[j]
        k=x.sid[j]
        basis=x.raw[j]/x.ratio[j]
        end=start+rule.hold-1
        pending=db.days+10
        blockedExit=False
        reason=0
        last=1.
        sid=x.seg[j]
        def above(d):
            past=db.tape[db.lut[d-4:d+1,k],C]
            return past[-1]>past.mean()+1.e-9
        below=not above(start-1) if cross else True
        for t in range(start,min(end+1,db.days)):
            q=db.tape[db.lut[t,k]]
            op,cl,hi,lo=q[O:L+1]/basis
            good=q[SEG]==sid
            blocked=good and hi==lo and hi<.72*last
            if not good or (blocked and t==end):
                reason=BREAK;px=(cl if good else last)*(1-rule.haircut)
            elif blocked:
                pending=t+1
                blockedExit=True
            elif t>=pending:
                reason=STOP if blockedExit else RECOVER
                px=op
            elif t==end:
                reason=TIME;px=cl
            else:
                here=above(t)
                if (not here):below=True
                if below and here and pending>db.days:
                    pending=t+lag
                    blockedExit=False
            last=cl
            if reason:
                px*=1.-rule.stop_extra if reason==STOP else 1.
                break
        net=px*(1.-rule.slip)*(1.-FEE-db.tax[t])/(1.+FEE)-1. if reason else 0.
        if lag==1 and not cross:
            assert reason==y.reason[j] and (not reason or t==y.end[j]) and abs(net-y.net[j])<1.e-10
        y.end[j]=t if reason else -1
        y.reason[j]=reason
        y.net[j]=net
    return y


def offer(z,mode='liquid',tag='regular',*,supplement=None,rank=None,rule=None):
    """R2 orders always take priority, including on joint signals."""
    if mode not in DETAIL or tag not in ('regular','hard'):raise ValueError('mode')
    db=z.db
    if rule is None:rule=HARD if tag=='hard' else NORMAL
    active=z.mask.get(mode,z.liquid) if supplement is None else supplement
    if (db.allowed[z.t]&active).any():raise ValueError('gate')
    local=np.flatnonzero(z.orig|active)
    i=z.i[local]
    main=z.orig[local]
    alt=~main
    x=execute(db,i,Bid('open',slip=rule.slip))
    y=play(db,x,rule)
    new=None
    if mode in ('defer','trueCross'):
        new=exit_at_mean(db,x,rule,lag=2 if mode=='defer' else 1,cross=mode=='trueCross')
    elif mode in TAKE:new=play(db,x,replace(rule,hold=TAKE[mode],recovery=''))
    elif mode in CUT:new=play(db,x,replace(rule,risk=CUT[mode]))
    elif mode in PROFIT:new=play(db,x,replace(rule,gain=PROFIT[mode],through=rule.slip))
    elif mode in LIMIT:new=play(db,execute(db,i,Bid('open',ceiling=LIMIT[mode],slip=rule.slip)),rule)
    elif mode=='breakout':
        bid=Bid('plus1',slip=rule.slip,cross=rule.slip)
        out=rise(SimpleNamespace(db=db,base=execute(db,i,bid),bid=bid))
        new=play(db,out,rule)
    elif mode=='lag':
        new=play(db,delayed(db,x,rule.slip),rule)
        y=replace(y,start=replace(y.start,wait=2))
    if new is not None:y=combine(y,new,alt)
    secondary=z.orders.get(mode,z.order) if rank is None else rank
    values=np.where(main,z.order[local],secondary[local])
    amount=np.where(main,.10,{'small':.05,'middle':.075}.get(mode,.1))
    src=feed(db,y,'extra',sort=ranked(values,main),daily=2,cap=amount)
    if mode=='oneSeat':
        for t,row in enumerate(src.queue):
            extra=[j for j in row if alt[j]]
            src.queue[t]=[j for j in row if main[j]]+extra[:1]
    return SimpleNamespace(src=src,alt=set(i[alt]),primary=set(i[main]),
       extra=alt,mode=mode,local=local)


def verify(z,q,tag):
    ref,alt,primary=queued(z,'liquid',tag)
    assert q.src.queue==ref.queue and q.alt==alt and q.primary==primary
    np.testing.assert_equal(q.src.ids,ref.ids)
    np.testing.assert_equal(q.src.cap,ref.cap)
    np.testing.assert_equal(q.src.y.end,ref.y.end)
    np.testing.assert_equal(q.src.y.net,ref.y.net)
    rule=NORMAL if tag=='regular' else HARD
    shadow=exit_at_mean(z.db,ref.y.start,rule)
    np.testing.assert_equal(shadow.end,q.src.y.end)
    emit('rsLiquidProof',group=tag,eligible=z.liquid.sum(),duplicate=(z.liquid&z.orig).sum(),
        r2=len(primary),extra=len(alt),compared=shadow.fill.sum(),
        recovered=(shadow.reason==RECOVER).sum(),net=np.abs(shadow.net-q.src.y.net).max())


def terminal(q,last,mature=False):
    """Do not let a delayed entry hold a reservation beyond the study."""
    if q.mode!='lag' and not mature:return q.src
    queue=q.src.queue.copy()
    for t in range(max(0,last-12),last):
        queue[t]=[j for j in queue[t] if t+1+int(q.mode=='lag' and q.extra[j])+9*int(mature)<=last]
    return replace(q.src,queue=queue)
