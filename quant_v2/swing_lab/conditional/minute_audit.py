"""Research over publicly observable intraday bars. No real orders or live feed.

A high is a trade, not a quote or a fill. Stop simulation requires additional
penetration and a possible price in the crossing minute. The delayed case
uses only information in fully closed bars. This is not a 20-day RVOL test.
"""
from dataclasses import dataclass
from collections import Counter
from datetime import datetime
from pathlib import Path
import hashlib,json,math
import numpy as np
from .orders import lines,Bid,snap
from .public_minutes import N
from ..data import FEE

CAL=['20261208','20261209','20261210','20261211','20261214','20261215','20261216']
AUCTION=390
# No opening trade in the closing call. Last continuous minute is 15:19.
CONT=380


@dataclass
class Day:
    key:str
    at:np.ndarray
    o:np.ndarray
    h:np.ndarray
    l:np.ndarray
    c:np.ndarray
    v:np.ndarray
    @property
    def full(self):return len(self.at)==381
    @property
    def initial(self):return len(self.at)>=5 and np.array_equal(self.at[:5],np.arange(5))
    @property
    def closed(self):return len(self.at)>0 and self.at[-1]==AUCTION
    @property
    def close(self):return self.c[-1]
    @property
    def volume(self):return self.v.sum()


def parse(payload):
    data={t:[] for t in CAL}
    for r in json.loads(payload):
        t=r['localDateTime']
        clock=datetime.strptime(t,'%Y%m%d%H%M%S')
        pos=(clock.hour-9)*60+clock.minute
        if not (0<=pos<CONT or pos==AUCTION) or t[:8] not in data:continue
        assert not clock.second
        a,b,c,d,v=[r[k] for k in ('openPrice','highPrice','lowPrice','currentPrice','accumulatedTradingVolume')]
        if not (0<c<=min(a,d)<=max(a,d)<=b and v>0):raise ValueError('bar')
        data[t[:8]].append((pos,a,b,c,d,v))
    result=[]
    for key,z in data.items():
        z.sort()
        if len(set(x[0] for x in z))!=len(z):raise ValueError('duplicate')
        x=np.array(z,float).reshape(-1,6).T
        result.append(Day(key,x[0].astype(int),*x[1:]))
    return result


def first(x):
    ii=np.flatnonzero(x)
    return int(ii[0]) if len(ii) else -1


def up(value,board,how='up'):return float(snap(value,board,True,how))


def rvol(days,j,minute):
    # At least three earlier observations of exactly the same clock window.
    values=[]
    for d in days[max(0,j-20):j]:
        if d.initial and len(d.at)>minute and d.at[minute]==minute:
            values.append(d.v[:minute+1].sum())
    if len(values)<3 or len(days[j].at)<=minute or days[j].at[minute]!=minute:return None
    return days[j].v[:minute+1].sum()/np.mean(values)


def place(d,base,goal,cap,board,start=0,mode='instant',volume=0,slip=.001,cross=.001):
    if goal>cap:return 'cap',None
    i=first((d.at>=start)&(d.at<CONT)&(d.h>=goal))
    if i<0:return 'unreached',None
    trigger=i
    if mode in ('late','volume'):
        j=first((d.at>=start)&(d.at<CONT-1)&(d.c>=goal)&(d.v.cumsum()>volume))
        if j<0:return 'incomplete',None
        if j+1>=len(d.at) or d.at[j+1]!=d.at[j]+1:return 'missing',None
        i=j+1
        if d.o[i]<goal:return 'fell',None
    p=up(max(goal,d.o[i])*(1.+slip),board)
    if p>cap:return 'gap',None
    if d.h[i]<p or (d.o[i]<goal and d.h[i]<goal*(1+cross)-1.e-8):return 'touch',None
    return 'filled',dict(i=i,raw=p,trigger=trigger,base=base,late=d.o[i]<goal)


def liquidate(d,item,board,risk=.04,gain=.08,slip=.001,optimistic=False):
    i,p=item['i'],item['raw']
    low=up(p*(1-risk),board,'down')
    goal=up(p*(1+gain),board)
    def net(v):return ((v*(1.-slip)*(1.-FEE-.002))/(p*(1.+FEE))-1)*100
    pre=bool((d.l[:i]<=low).any())
    unsure=bool(item['late'] and d.l[i]<=low<d.c[i])
    lowAt=d.l[i:].copy()
    if optimistic and item['late']:lowAt[0]=min(p,d.c[i])
    below=first(lowAt<=low)
    above=first((d.h[i:]>=goal*1.001)|((np.arange(i,len(d.at))>i)&(d.o[i:]>=goal)))
    same=below==above and below>=0
    if same and below>0 and d.o[i+below]>=goal:below=-1
    if below!=-1 and (above<0 or below<=above):
        z=net(min(low,d.o[i+below]) if below else low)
        why='stop'
    elif above!=-1:
        z=net(max(goal,d.o[i+above]) if above else goal)
        why='hit'
    else:
        z=net(d.close) if d.closed else None
        why='time' if d.closed else 'unknown'
    # Same fill and price, deliberately ignore ordering on the daily bar.
    daily=net(low) if d.l.min()<=low else net(goal) if d.h.max()>=goal*1.001 else net(d.close) if d.closed else None
    return dict(reason=why,pre=pre,unsure=unsure,same=same,daily=daily,minute=z,highBefore=bool((d.h[:i]>=goal*1.001).any()),
                falseStop=bool(d.l.min()<=low and below<0 and d.closed),
                closeNet=net(d.close) if d.closed else None)


def session(days,j,k,board,mode='instant',risk=.04,gain=.08,slip=.001,cross=.001):
    p,d=days[j-1],days[j]
    if not p.closed:return dict(state='priorMissing')
    if not len(d.at):return dict(state='missing')
    start=0
    base=p.close
    ratio=None
    if k in ('orb','orbRvol','ep'):
        if not d.initial:return dict(state='openingMissing')
        start=5
        if k in ('orbRvol','ep'):
            ratio=rvol(days,j,4)
            if ratio is None:return dict(state='warmup')
            if ratio<(2 if k=='ep' else 1.5):return dict(state='rvol')
        if k=='ep' and d.o[0]<1.10*base:return dict(state='smallGap')
        goal=up(d.h[:5].max(),board,'above')
        cap=up(min(base*(1.30 if k=='ep' else 1.05),goal*1.015),board,'down')
    else:
        goal,cap=lines(base,p.h.max(),0.,board,True,Bid(k))
    vol=max(p.volume,100000)
    state,result=place(d,base,float(goal),float(cap),board,start,mode,vol if mode=='volume' else 0,slip,cross)
    a=dict(state=state,complete=p.full and d.full,goal=100*(goal/base-1))
    if k in ('plus1','plus4','high'):
        # Original daily feasibility model. Includes closing auction extremes.
        cost=up(max(goal,d.o[0])*(1+slip),board)
        a['coarse']=bool(goal<=cap and cost<=cap and d.h.max()>=cost and
                         (d.o[0]>=goal or d.h.max()>=goal*(1+cross)-1.e-8) and d.h.max()!=d.l.min())
    if not result:return a
    k0=result['trigger']
    i=result['i']
    gross=d.v.cumsum()
    a.update(afterOpen=bool(i),wait=int(d.at[i]),late=result['late'],gap=100*(result['raw']/base-1),
             before=bool(k0>0 and gross[k0-1]>vol),byEnd=bool(gross[k0]>vol),eventual=bool(d.volume>vol),
             rising=bool(d.close>=base*1.04) if d.closed else None)
    a.update(liquidate(d,result,board,risk,gain,slip))
    a['positivePath']=liquidate(d,result,board,risk,gain,slip,True)['minute']
    return a


def summary(records):
    """Aggregate only. Small case counts contribute coverage but no profit cells."""
    status=Counter(z['state'] for _,_,z in records)
    trades=[(s,j,z) for s,j,z in records if z['state']=='filled']
    done=[(s,j,z) for s,j,z in trades if z['minute'] is not None]
    y=[r for _,_,r in done]
    d=dict(eligible=len(records),states=dict(status),n=len(done),filled=len(trades),
           dates=len(set(j for s,j,z in done)),names=len(set(s for s,j,z in done)),
           coarse=sum(z.get('coarse',False) for _,_,z in records),
           coarseOnly=sum(z.get('coarse',False) and z['state']!='filled' for _,_,z in records))
    for field in ('late','afterOpen','before','byEnd','eventual','rising','pre','falseStop','unsure','same','highBefore'):
        d[field]=sum(bool(v[field]) for v in y)
    d.update(exit=dict(Counter(v['reason'] for v in y)))
    if len(done)<10:return d
    for field in ('minute','daily','closeNet','positivePath','gap','wait'):
        vals=[z[field] for z in y if z[field] is not None]
        if len(vals)>=10:d[field]=float(np.mean(vals))
    a=np.array([z['minute'] for z in y])
    d.update(win=100.*float((a>0).mean()),median=float(np.median(a)),
             offered=100.*len(done)/len(records),order=float(a.sum()/len(records)))
    # Never infer a long-run standard error from at most six sessions.
    calendar=np.array([j for _,j,_ in done])
    if d['dates']>=3:
        values=[a[calendar!=j].mean() for j in np.unique(calendar)]
        d.update(leave=[float(min(values)),float(max(values))])
    return d


def profile(folder):
    sha=hashlib.sha256()
    x=[]
    for i in range(N*2):
        raw=(Path(folder)/('%03d.json'%i)).read_bytes()
        sha.update(hashlib.sha256(raw).digest())
        x.append(parse(raw))
    rows=[(s,j) for s in range(len(x)) for j in range(1,len(CAL))]
    coverage=dict(n=len(x),schedules=len(x)*len(CAL),complete=sum(int(z.full) for r in x for z in r),
                  closed=sum(int(z.closed) for r in x for z in r),minutes=sum(len(z.at) for r in x for z in r),
                  first=CAL[0],last=CAL[-1],sourceHash=sha.hexdigest())
    out=[]
    for k in ('plus1','high','plus4','orb','orbRvol','ep'):
        for mode in ('instant','late','volume'):
            if mode=='volume' and k!='plus4':continue
            if mode=='late' and k=='ep':continue
            for label,kw in [('fast',{}),('slow',dict(risk=.07,gain=.15)),('hard',dict(slip=.002,cross=.002))]:
                if mode!='instant' and label!='fast':continue
                r=[(s,j,session(x[s],j,k,s%2,mode,**kw)) for s,j in rows]
                for mask in ('all','complete','KOSPI','KOSDAQ'):
                    if mask!='all' and (mode!='instant' or label!='fast'):continue
                    sub=[it for it in r if mask=='all' or (mask=='complete' and x[it[0]][it[1]].full and x[it[0]][it[1]-1].full)
                         or (mask=='KOSPI' and it[0]%2==0) or (mask=='KOSDAQ' and it[0]%2==1)]
                    out.append(dict(group=mask,bid=k,mode=mode,rule=label,**summary(sub)))
    return dict(coverage=coverage,results=out)


if __name__=='__main__':
    import sys
    Path(sys.argv[2]).write_text(json.dumps(profile(sys.argv[1]),ensure_ascii=False,allow_nan=False,indent=2))
