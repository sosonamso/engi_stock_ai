"""Bounded minute replay. No names, tickets, raw bars or balances are logged."""
from collections import Counter,defaultdict
from dataclasses import dataclass
import gzip
import json
import os
import sys
import traceback
import numpy as np

from ...data import SEG,O,C,H,L,RAW,FEE
from ...evaluate import emit
from ..orders import Bid
from .nu_inputs import DAY0,LAST,NAMES,recent
from .micro import CONT,net,settle,order_size
from .parity import decide,rules
from .panelstats import Case
from .deployment import capacity
from .rulecheck import bracket
from .venues import normal,quality

SIZES=(10,30,100,300)
MODES=('start','breakout','hold','skip','start1','break1','start15m','break15m')
PRIMARY=MODES[:2]
CAPS=('base','flat','q25','median')


@dataclass
class Signal:
    t:int
    weight:float
    adv:float
    case:Case
    common:bool
    history:tuple
    later:dict


def require_offline():
    for k in ('GH_TOKEN','KRX_TOKEN','NHPLUG_APP_KEY','NHPLUG_APP_SECRET'):
        if os.environ.get(k):raise ValueError('offline')


def ticket_data(bar):
    if not bar[SEG] or not bar[O]:return []
    ratio=bar[RAW]/bar[O]
    return [round(bar[i]*ratio)for i in (O,H,L,C)]


def aligned(root,s,dates,bars):
    valid={}
    quality_log=Counter()
    daily=root/('history%d.gz'%s)
    raw=root/('series%d.gz'%s)
    if not daily.exists()or not raw.exists():
        return {},quality_log
    with gzip.open(daily,'rt') as f:reg=json.load(f)['regular']
    groups=defaultdict(list)
    with gzip.open(raw,'rt')as f:
        for day,*z in json.load(f):groups[day].append(z)
    for t,key in enumerate(dates):
        if key not in reg or key not in groups:continue
        d=normal(key,groups[key])
        q=quality(d,reg[key])
        check=ticket_data(bars[t])==list(reg[key][:4])
        quality_log.update(observed=1,OHLC=q.get('prices',0),volume=q.get('V',0),
            exact=q.get('strict',0),archivePrices=int(check),minutes=q.get('bars',0))
        # A missing open minute with later valid trades remains a gap in the clock.
        if q.get('strict') and check:
            valid[t]=d
            quality_log.update(used=1)
    return valid,quality_log


def later(bars,t):
    ratio=bars[t,RAW]/bars[t,O]
    end=min(len(bars),t+10)
    prev=bars[t,SEG]
    mark=bars[t,C]
    broken=False
    q={}
    for j in range(t,end):
        age=j+1-t
        broken=bool(broken or bars[j,SEG]!=prev)
        if not broken:mark=bars[j,C]
        if age in (1,3,5,10):q[age]=(mark*ratio*(.7 if broken else 1.),broken)
    return q


def records(dates,raw,quotes,orders,ticket,allowed):
    answer={k:[]for k in NAMES}
    counts=[Counter()for k in NAMES]
    dates_ok=[]
    eligible=[]
    for t in range(1,len(dates)):
        if not DAY0<=dates[t]<=LAST or not allowed[t-1]:continue
        eligible.append(dates[t])
        pair=[]
        for j,k in enumerate(NAMES):
            row=orders[j,t-1]
            if len(set(row))!=10:raise ValueError('orders')
            z=ticket[j,t-1]
            common=set(orders[1-j,t-1])
            high=set(np.argsort(z[:,3],kind='stable')[-2:])
            current=[]
            a=counts[j]
            for index,i in enumerate(row):
                market,seg,base,atr,value,ratio=z[index]
                before,after=raw[t-1:t+1,i]
                assert before[SEG]==seg and ticket_data(before)[3]==base
                a.update(orders=1)
                if not (seg==after[SEG] and after[O]>0 and np.isclose(after[RAW]/after[O],ratio,rtol=1.e-6,atol=0.)):
                    a.update(disrupted=1)
                    continue
                if t not in quotes[i]:
                    a.update(unverified=1)
                    continue
                h=tuple(quotes[i].get(u)for u in range(t-10,t))
                a.update(verified=1,prior10=int(all(x is not None for x in h)))
                case=Case(i,int(base),int(market),quotes[i][t])
                if not case.d.key==dates[t]:raise ValueError('date')
                marks=later(raw[:,i],t)
                assert abs(case.d.close-marks[1][0])<.5
                marks[1]=(case.d.close,False)
                current.append(Signal(t,.05 if index in high else .10,float(np.expm1(value)),
                                   case,i in common,h,marks))
            a.update(complete=int(len(current)==10))
            pair.append(current)
        if all(len(v)==10 for v in pair):
            dates_ok.append(dates[t])
            for k,v in zip(NAMES,pair):answer[k].extend(v)
    for k,q in zip(NAMES,counts):
        items=answer[k]
        emit('rsNuCoverage',mode=k,first=eligible[0]if eligible else '',last=eligible[-1]if eligible else '',
            dates=len(eligible),pairedDates=len(dates_ok),paired=len(items),
            common=sum(r.common for r in items),issues=len({r.case.issuer for r in items}),
            firstPaired=dates_ok[0]if dates_ok else '',lastPaired=dates_ok[-1]if dates_ok else '',
            **{x:q[x]for x in ('orders','disrupted','unverified','verified','prior10','complete')})
    return answer


def collect(root):
    with np.load(root/'two.npz',allow_pickle=False)as a:
        raw=a['raw']
        dates=a['dates'].tolist()
        orders=a['orders']
        ticket=a['ticket']
        allowed=a['allowed']
        assert dates[-1]==LAST and len(dates)==60
        assert orders.shape==(2,len(dates),10)
    quotes={}
    totals=Counter()
    for i in np.unique(orders):
        quotes[i],v=aligned(root,i,dates,raw[:,i])
        totals.update(v)
    emit('rsNuBars',series=len(quotes),**totals)
    return records(dates,raw,quotes,orders,ticket,allowed)


def estimate(history,start,duration,volume):
    if len(history)!=10 or any(x is None for x in history):return None
    if start<0 or duration<1:raise ValueError('clock')
    end=min(CONT,start+duration)
    qty=[]
    for d in history:
        ok=(d.at>=start)&(d.at<end)
        qty.append(np.floor(d.v[ok]*volume).sum())
    return np.floor(np.percentile(qty,[25,50])).astype(int)


def model(r,kind,size):
    c=r.case
    event=c.signal(Bid('plus1'))
    w=rules()[kind]
    v=decide(c,event,kind,w)
    wanted=min(size*1.e6*r.weight,r.adv*capacity(0))
    base=order_size(v.cap,wanted)
    start=0 if kind.startswith('start') else 1 if kind=='skip' else (
          int(c.d.at[event.trigger])+w.reaction if event.trigger>=0 else -1)
    limits={'base':base}
    if kind in PRIMARY:
        limits['flat']=min(base,order_size(v.cap,r.adv*capacity(5)))
        prior=estimate(r.history,start,w.duration,w.volume)if start>=0 else None
        if prior is not None:
            if any(d.key>=c.d.key for d in r.history):raise ValueError('look-ahead')
            lower,mid=prior
        else:lower=mid=base
        limits.update(q25=min(base,lower),median=min(base,mid))
    original=settle(v.parts,base)
    for k,order in limits.items():
        qty=int(order)
        fill=settle(v.parts,qty)
        assert 0<=fill.qty<=qty<=base
        assert fill.qty==min(qty,original.qty)
        cost=fill.spent*(1+FEE)
        assert 0<=cost<=wanted+.001
        if fill.qty:assert fill.first>=start and fill.last<min(CONT,start+w.duration)
        used=int(fill.qty==qty and qty>0)
        complete=int(fill.qty==base and base>0)
        ok=bool(base and v.live)
        pred=(qty-original.qty)/base if ok else 0.
        report=dict(n=1,active=int(v.live),possible=int(ok),zero=int(not base),submitted=int(qty>0),
            trigger=int(event.trigger>=0),reduced=int(qty<base),fills=int(fill.qty>0),
            full=used,originalFull=complete,partial=int(qty>fill.qty>0),
            cutFull=int(used and not complete),received=fill.qty,desired=base,after=qty,
            fraction=fill.qty/base if base else 0.,original=original.qty/base if base else 0.,
            deployed=cost,asked=wanted,priced=base*v.cap*(1+FEE),budget=qty*v.cap*(1+FEE),
            predicted=qty/base if ok else 0.,bias=pred,absolute=abs(pred),
            fallback=int(k in ('q25','median') and ok and prior is None),
            light=int(fill.qty>0 and fill.price<c.base*1.01),
            common=int(r.common))
        pnl={h:(net(fill.price,price),int(broken))for h,(price,broken)in r.later.items()}
        yield k,dict(**report,t=r.t,adv=bracket(r.adv),pnl=pnl)


def summary(a):
    if not a:return dict(n=0)
    q=Counter()
    for r in a:
        q.update({k:v for k,v in r.items()if k not in ('t','adv','pnl')})
    m={k:q[k]for k in ('n','active','possible','zero','submitted','trigger','reduced','fills','full',
                       'originalFull','partial','cutFull','common','fallback','light')}
    m['dates']=len(set(r['t']for r in a))
    if len(a)<10:return m
    assert q['full']+q['partial']==q['fills'] and q['cutFull']+q['originalFull']==q['full']
    m.update(share=100*q['fraction']/len(a),paid=100*q['deployed']/q['asked'],
        placed=100*q['budget']/q['asked'],amount=q['deployed']/1.e6,wanted=q['asked']/1.e6,
        filledOnSent=100*q['deployed']/q['budget'] if q['budget'] else None,
        meanUse=100*np.mean([r['deployed']/r['asked']for r in a]))
    if q['possible']>=10:
        m.update(predicted=100*q['predicted']/q['possible'],actual=100*q['original']/q['possible'],
                 bias=100*q['bias']/q['possible'],mae=100*q['absolute']/q['possible'])
    return m


def marks(a,h):
    group=[r for r in a if h in r['pnl']]
    if not group:return
    fills=sum(r['fills']for r in group)
    q=dict(horizon=h,n=len(group),fills=fills,dates=len({v['t']for v in group}))
    if fills>=10:
        ret=np.array([v['pnl'][h][0]for v in group])
        cash=np.array([v['deployed']for v in group])
        price=np.array([v['asked']for v in group])
        flag=cash>0
        q.update(win=100*(ret>0).sum()/fills,avg=ret[flag].mean(),weighted=ret@cash/cash.sum(),
            ev=(ret*cash/price).mean(),toWanted=ret@cash/price.sum(),share=100*cash.sum()/price.sum(),
            broken=sum(r['pnl'][h][1]and r['fills']for r in group))
    return q


def paired(x,y):
    if not len(x)==len(y)or len(x)<10:raise ValueError('cases')
    t=np.array([q['t']for q in x])
    assert np.array_equal(t,[q['t']for q in y])
    dates=np.unique(t)
    def fraction(z):
        a=np.array([[v['deployed'],v['asked']]for v in z])
        if not all((t==day).sum()==10 for day in dates):raise ValueError('incomplete day')
        def ratio(z):
            cost,raw=z.sum(0)
            return 100*cost/raw
        return ratio(a),np.array([ratio(a[t==day])for day in dates]),np.array(
           [ratio(a[t!=day])for day in dates])if len(dates)>=3 else None
    a,b,c=fraction(x)
    d,e,f=fraction(y)
    p=dict(n=len(x),days=len(dates),diff=d-a,dayMean=(e-b).mean(),better=(e>b+1.e-8).sum())
    if len(dates)>=3:p.update(minDelete=(f-c).min(),maxDelete=(f-c).max())
    return p


def examine(bank,amounts=SIZES,modes=MODES):
    if not bank['B']:return
    for size in amounts:
        for mode in modes:
            if mode not in PRIMARY and size!=100:continue
            layouts={}
            for key,records in bank.items():
                tab=defaultdict(list)
                for r in records:
                    for option,item in model(r,mode,size):
                        tab[option].append(item)
                for option,rows in tab.items():
                    meta=dict(mode=mode,size=size,model=key,cap=option)
                    layouts[key,option]=rows
                    emit('rsNuVolume',**meta,**summary(rows))
                    for h in ((1,3,5,10)if option=='base'and mode in PRIMARY else (1,)):
                        term=marks(rows,h)
                        if term:emit('rsNuMark',**meta,**term)
                    if option=='base'and mode in PRIMARY:
                        for spec in ('small','mid','large','shared','unique'):
                            if spec in ('shared','unique'):part=[v for v in rows if bool(v['common'])==(spec=='shared')]
                            else:part=[v for v in rows if v['adv']==spec]
                            emit('rsNuSlice',**meta,part=spec,**summary(part))
            for cap in CAPS if mode in PRIMARY else ('base',):
                q=paired(layouts['B',cap],layouts['NU',cap])
                emit('rsNuPair',mode=mode,cap=cap,size=size,**q)


if __name__=='__main__':
    try:
        require_offline()
        examine(collect(recent.folder()))
        print('LAB_COMPLETE nh_nuvolume',flush=True)
    except Exception as exc:
        print('NU_TAPE_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
