"""Daily account simulator. Use the previous close's orders, no same-day reinvestment."""
from dataclasses import dataclass
import datetime as dt
import math
import numpy as np

# target, initial stop, maximum life, trailing distance, scale out half at target
RULES={'H10':(None,None,10,None,False),'A':(.05,.03,5,None,False),'B':(.07,.04,10,None,False),
       'C':(.10,.05,10,None,False),'D':(.15,.07,20,None,False),
       'E':(None,.05,20,.07,False),'F':(.05,.04,20,.07,True)}
WIDTHS={'D3':.03,'D5':.05,'D':.07,'D10':.10,'D12':.12,'D15':.15,'D0':None}
for key,sl in WIDTHS.items():
    RULES[key]=(.15,sl,20,None,False)
SLIP=.0005
FEE=.00015
def tax(day):
    for start,rate in [('20251229',.002),('20241227',.0015),('20231227',.0018),
                       ('20221228',.002),('20201229',.0023),('20190530',.0025)]:
        if day>=start:
            return rate
    return .003


@dataclass
class Position:
    sid:int
    segment:int
    amount:int
    base:float
    unit:float
    cost:float
    mark:float
    high:float
    days:int=0
    paid:float=0.
    partial:bool=False
    lost:bool=False

def event(op,hi,lo,stop,take):
    # Prices relative to adjusted entry. A limit sell gaps to the opening price.
    if op<=stop+1e-10:
        return 'stop',op
    if op>=take-1e-10:
        return 'target',op
    if lo<=stop+1e-10:
        return 'stop',stop
    if hi>=take-1e-10:
        return 'target',take
    return '',0.

def step(p,b,rule,forced,cut,slippage,levy):
    tp,sl,h,trail,half=rule
    p.days+=1
    seg,o,c,high,low,raw=b
    before=p.paid
    if seg!=p.segment:
        p.lost=True
    if p.lost:
        # Quarantine unlinked positions until maturity. Recovery is a scenario, not a trade.
        if p.days>=h or forced:
            p.paid+=p.amount*p.unit*p.mark*(1-cut)*(1-levy-FEE-slippage)
            p.amount=0
            return 'unresolved',p.paid-before
        return '',0.
    op,cl,hi,lo=o/p.base,c/p.base,high/p.base,low/p.base
    fixed=1-sl if sl else -1
    if trail and (not half or p.partial):
        fixed=max(fixed,p.high*(1-trail))
    limit=1+tp if tp and not p.partial else math.inf
    action,v=event(op,hi,lo,fixed,limit)
    # If locked on a severe down day, defer the order to the next tradable day.
    if hi==lo and hi<p.mark*.72 and not forced:
        p.mark=cl
        return '',0.
    if action=='target' and half and p.amount>=2:
        n=p.amount//2
        p.paid+=n*p.unit*v*(1-slippage)*(1-FEE-levy)
        p.amount-=n
        p.partial=True
        # If the open already triggered the first sale, the remaining stop can still hit today.
        action,v=('stop',fixed) if op>=limit and lo<=fixed else ('',0.)
    if not action and (p.days>=h or forced):
        action,v=('time' if p.days>=h else 'end'),cl
    if action:
        p.paid+=p.amount*p.unit*v*(1-slippage)*(1-FEE-levy)
        p.amount=0
    p.mark=cl
    p.high=max(p.high,hi)
    return action,p.paid-before


def can_buy(previous,current):
    # Limit opening bids to 128% of yesterday's adjusted close. No intraday high/low filter.
    return (previous[0]==current[0] and np.isfinite(current[5]) and current[5]>0
            and 0<current[1]<=1.28*previous[2])


def account(env,orders,rule_name,start,stop,slippage=SLIP,cut=.30,lag=1,rolling=False):
    bars,dates=env
    # Entries and exits inclusive, no position is carried between independent tests.
    first=next(i for i,v in enumerate(dates) if v>=start)
    last=max(i for i,v in enumerate(dates) if v<=stop)
    initial=100_000_000.
    cash=nav=peak=initial
    opened=[];pnl=[];lives=[];daily=[];exposure=[];yearly={}
    nstop=nearly=ntarget=nloss=scaled=nforced=invest=0
    dd=0.;worst=0.
    rule=RULES[rule_name]
    for t in range(first,last+1):
        day=dates[t];levy=tax(day);yr=day[:4]
        if yr not in yearly:
            yearly[yr]=[nav,nav]
        ids=orders.get(t-lag,()) if t-lag>=first else ()
        free=10 if rolling else (10-len(opened))
        if free>0 and len(ids)>0 and cash>0:
            slot=min(nav/(100 if rolling else 10),cash/free)
            held=set(p.sid for p in opened)
            for sid in ids:
                if free<=0:
                    break
                if not rolling and sid in held:
                    continue
                seg,op,cl,hi,lo,raw=bars[t,sid]
                if seg!=bars[t-lag,sid,0] or not can_buy(bars[t-1,sid],bars[t,sid]):
                    continue
                unitcost=raw*(1+slippage)*(1+FEE)
                amount=int(min(slot,cash)/unitcost)
                if amount<1:
                    continue
                cash-=amount*unitcost
                opened.append(Position(sid,seg,amount,op,raw,amount*unitcost,1.,1.))
                free-=1
        if cash<-.001:raise ValueError('negative cash')
        invest+=bool(opened)
        exposure.append(1-cash/nav)
        keep=[];mtm=0
        for p in opened:
            status,flow=step(p,bars[t,p.sid],rule,t==last,cut,slippage,levy)
            cash+=flow
            if not status:
                keep.append(p)
                mtm+=p.amount*p.unit*p.mark
            else:
                nstop+=status=='stop'
                nearly+=status=='stop' and p.days<=5
                ntarget+=status=='target'
                nloss+=status=='unresolved'
                nforced+=status=='end'
                scaled+=p.partial
                pnl.append(p.paid/p.cost-1)
                lives.append(p.days)
        opened=keep
        if not rolling and len(opened)>10:
            raise ValueError('slots')
        old=nav;nav=cash+mtm
        peak=max(nav,peak);dd=min(dd,nav/peak-1)
        daily.append(nav/old-1)
        worst=min(worst,daily[-1]);yearly[yr][-1]=nav
    if opened or abs(cash-nav)>.01 or not np.isfinite(nav):
        raise ValueError('account ledger')
    n=len(pnl)
    def stamp(s):return dt.datetime.strptime(s,'%Y%m%d').date()
    duration=(stamp(dates[last])-stamp(dates[first])).days+1
    if start.endswith('0101') and stop.endswith('1231'):
        duration=(stamp(stop)-stamp(start)).days+1
    values=np.array(pnl)
    annual=(nav/initial)**(365.2425/duration)-1
    return dict(final=round(nav),ret=nav/initial-1,cagr=annual,dd=dd,trades=n,
                win=float((values>0).mean()) if n else 0.,avg=float(values.mean()) if n else 0.,
                life=float(np.mean(lives)) if n else 0.,exposure=float(np.mean(exposure)),
                stop=nstop,early=nearly,target=ntarget,unknown=nloss,partial=scaled,end=nforced,
                worst=worst,active=invest/len(daily),cashdays=len(daily)-invest,
                annual={yr:b/a-1 for yr,(a,b) in yearly.items()})


def matched(env,orders,start,stop):
    """Same fixed entry panel for every stop. Rebound starts from next session."""
    bars,dates=env
    last=max(i for i,v in enumerate(dates) if v<=stop)
    counts={r:dict(trades=0,stop=0,early=0,target=0,expire=0,follow=0,
                   recover=0,later15=0,finish=0,unknown=0,ambig=0,net=0.,slmean=0.,
                   fast_n=0,fast_recover=0,fast_target=0,fast_finish=0,
                   paired=0,paired_stop=0,paired_target=0,paired_positive=0,
                   paired_net=0.,paired_d=0.,paired_better=0,paired_worse=0) for r in WIDTHS}
    for i,ids in orders.items():
        if dates[i]<start or i+20>last:continue
        for sid in ids:
            base=bars[i+1,sid]
            if not can_buy(bars[i,sid],base):
                continue
            path=bars[i+1:i+21,sid]
            complete=np.all(path[:,0]==base[0])
            ratios=path[:,1:5]/base[1]
            fast_d=None
            for name,sl in WIDTHS.items():
                s=counts[name];s['trades']+=1
                level=1-sl if sl else -1
                for k,(op,cl,hi,lo) in enumerate(ratios):
                    if path[k,0]!=base[0]:
                        s['unknown']+=1
                        break
                    action,price=event(op,hi,lo,level,1.15)
                    if hi==lo and hi<.72*(ratios[k-1,1] if k else 1):
                        if k==19:s['unknown']+=1
                        continue
                    if level<op<1.15 and lo<=level and hi>=1.15:s['ambig']+=1
                    if not action:
                        if k<19:continue
                        action,price='expire',cl
                    net=price*(1-SLIP)*(1-FEE-tax(dates[i+k+1]))/((1+SLIP)*(1+FEE))-1
                    s[action]+=1;s['net']+=net
                    if complete and name=='D' and action=='stop' and k<5:
                        fast_d=net
                    if fast_d is not None:
                        s['paired']+=1
                        s['paired_stop']+=int(action=='stop')
                        s['paired_target']+=int(action=='target')
                        s['paired_positive']+=int(net>0)
                        s['paired_net']+=net
                        s['paired_d']+=fast_d
                        s['paired_better']+=int(net>fast_d+1e-10)
                        s['paired_worse']+=int(net<fast_d-1e-10)
                    if action=='stop':
                        s['early']+=k<5;s['slmean']+=net
                        if complete and k<19:
                            s['follow']+=1
                            high=ratios[k+1:,2].max()
                            s['recover']+=int(high>=1-1e-10)
                            s['later15']+=int(high>=1.15-1e-10)
                            s['finish']+=int(ratios[-1,1]>1)
                            if k<5:
                                s['fast_n']+=1
                                s['fast_recover']+=int(high>=1-1e-10)
                                s['fast_target']+=int(high>=1.15-1e-10)
                                s['fast_finish']+=int(ratios[-1,1]>1)
                    break
    for rec in counts.values():
        if rec['trades']!=sum(rec[k] for k in ['stop','target','expire','unknown']):
            raise ValueError('exit counts')
    return counts
