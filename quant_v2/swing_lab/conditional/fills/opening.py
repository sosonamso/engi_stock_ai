"""Independent public universe for a single matched opening-range test.
No input may contain the private archive key or symbols from the B list.
All universe selections are defined by the April public snapshot.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass,replace
from datetime import date,timedelta
import csv,gzip,hashlib,io,json,os,re,sys,traceback
import numpy as np
from ..orders import Bid,snap
from ..benchmarks import download
from ..public_minutes import MANIFEST,tickers
from ...data import FEE
from ...evaluate import emit
from .clocksample import URL
from .micro import supplies,BASE,order_size,settle,net,CONT
from .venues import normal,quality
from .panelstats import Case
from .recent import folder

first=date(2026,11,6)
CAL=[(first+timedelta(days=d)).strftime('%Y%m%d') for d in range(41)
     if (first+timedelta(days=d)).weekday()<5]
assert CAL[-1]=='20261216' and len(CAL)==29


def public_codes(file):
    raw=file.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==MANIFEST
    parts=[]
    table=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    for name in ('KOSPI','KOSDAQ'):
        pool=[r for r in table if r['market'].startswith(name) and re.fullmatch('[0-9]{5}0',r['ticker'])]
        pool.sort(key=lambda r:-float(r['market_cap']))
        parts.append([r['ticker'] for r in pool[:200]])
    combined=[i for pair in zip(*parts) for i in pair]
    if len(combined)!=400 or len(set(combined))!=400 or combined[:80]!=tickers(file):
        raise ValueError('sample')
    return combined


def prepare():
    os.umask(0o077)
    root=folder()
    root.mkdir(mode=0o700)
    cap=root/'cap.csv'
    cap.write_bytes(download(URL))
    (root/'open_set.json').write_text(json.dumps(public_codes(cap)))


@dataclass
class Setup:
    name:int
    t:int
    prior:int
    board:int
    avg:float
    rate:float
    d:object
    checked:bool
    exits:tuple
    history:int


def exits(t,ref):
    out=[]
    failed=False
    last=ref[CAL[t]][3]
    for u in range(t,min(t+10,len(CAL))):
        p=ref.get(CAL[u])
        if not p or u>t and abs(p[3]-last)!=p[5]:failed=True
        if not failed:last=p[3]
        out.append((last*.7 if failed else last,failed))
    return tuple(out)


def samples(name,bars,daily):
    group=defaultdict(list)
    for day,*a in bars:
        if day in CAL:group[day].append(a)
    dates={}
    safe={}
    q=Counter(loaded=1,possible=len(CAL))
    for t,key in enumerate(CAL):
        series=normal(key,group.get(key,[]))
        if series is None or key not in daily:continue
        z=quality(series,daily[key][:5])
        dates[t]=series
        safe[t]=bool(z['strict'])
        q.update(usable=int(z['strict']),regular=int(z['verified']),volume=z['V'],
                 checked=1,initial=int(series.initial),first=int(series.at[0]==0))
    ans=[]
    for t,d in dates.items():
        if not d.initial or not d.closed:continue
        p=daily[CAL[t]]
        for width in (10,20):
            if t<width or not all(safe.get(i) for i in range(t-width,t)):continue
            v=daily[CAL[t-1]][3]
            if abs(p[3]-v)!=p[5]:continue
            old=[dates[i] for i in range(t-width,t)]
            amounts=np.mean([r.close*r.volume for r in old])
            first_mean=np.mean([sum(r.v[r.at<5]) for r in old])
            if first_mean<=0:continue
            ratio=sum(d.v[:5])/first_mean
            ans.append(Setup(name,t,v,name%2,amounts,ratio,d,safe[t],exits(t,daily),width))
    return ans,q


def load():
    cohorts=[]
    counts=defaultdict(Counter)
    for name in range(400):
        path=folder()/('open%d.gz'%name)
        if not path.exists():continue
        with gzip.open(path,'rt') as f:bars,ref=json.load(f)
        setups,q=samples(name,bars,ref)
        cohorts.extend(setups)
        counts['old' if name<80 else 'new'].update(q)
    for k,z in counts.items():emit('rsOpenCheck',group=k,**z)
    return cohorts


@dataclass(frozen=True)
class Ticket:
    record:Setup
    cap:int
    signal:bool
    first:int
    state:str
    pieces:tuple
    def fill(self,budget):
        return settle(self.pieces,order_size(self.cap,budget))


def trade(c,window=BASE,logic='orb',ceiling=.05):
    d=c.d
    e=Case(c.name,c.prior,c.board,d).signal(Bid('plus1'))
    cap=int(snap(c.prior*(1+ceiling),c.board,True,'down'))
    def skip(label):return Ticket(c,cap,False,-1,label,())
    if not c.checked:return skip('data')
    if d.o[0]>cap:return skip('gap')
    if logic=='now':
        start=5
    else:
        assert logic in ('orb','verify')
        price=int(snap(max(d.h[:5]),c.board,True,'above'))
        cap=min(cap,int(snap(price*1.015,c.board,True,'down')))
        if price>cap:return skip('above')
        reached=(d.c if logic=='verify' else d.h)>=price
        idx=np.flatnonzero((d.at>=5)&(d.at<CONT)&reached)
        if not len(idx):return skip('miss')
        start=int(d.at[idx[0]])+window.reaction
    status,pieces=supplies(d,replace(e,cap=cap),window,start)
    return Ticket(c,cap,True,start,status,pieces)


def settings():
    return dict(orb=(BASE,'orb',.05),now=(BASE,'now',.05),verify=(BASE,'verify',.05),
        fifteen=(replace(BASE,duration=15),'orb',.05),
        slow=(replace(BASE,reaction=3),'orb',.05),
        thin=(replace(BASE,volume=.01,slip=.002),'orb',.05),
        noCap=(replace(BASE,volume=0),'orb',.05),
        gap10=(BASE,'orb',.10))


def order(f,budget,days):
    c=f.record
    q=f.fill(budget)
    high=c.rate>=2
    mark,broken=c.exits[days-1]
    ret=net(q.price,mark)
    return dict(day=c.t,issuer=c.name,board=c.board,strong=high,rate=c.rate,
                enabled=int(f.signal),first=f.first,yes=int(q.qty>0),all=int(0<q.qty==q.ordered),
                ret=ret,filled=q.share,ev=q.share*ret,cash=q.spent*(1+FEE)/budget*ret,
                use=q.spent*(1+FEE)/budget,loss=int(broken),bad=int(not c.checked))


def breadth(seq):
    a=Counter()
    for r in seq:a.update(r)
    yes=[r for r in seq if r['yes']]
    groups=Counter(r['day'] for r in yes)
    n=len(yes)
    q=dict(n=len(seq),dates=len(set(r['day'] for r in seq)),signals=a['enabled'],hit=n,
           full=a['all'],partial=n-a['all'],days=len(groups),names=len(set(r['issuer'] for r in yes)),
           invalid=a['bad'],broken=sum(r['loss'] for r in yes),cluster=max(groups.values(),default=0))
    if n>=10:
        x=np.array([r['ret'] for r in yes])
        q.update(avg=x.mean(),med=np.median(x),win=100*(x>0).mean(),worst=x.min(),
                 share=100*a['filled']/n,ev=a['ev']/len(seq),cash=a['cash']/len(seq),
                 capital=100*a['use']/len(seq),noBest=np.sort(x)[:-1].mean(),
                 noTop3=np.sort(x)[:-3].mean(),early=100*np.mean([r['first']<30 for r in yes]))
        if len(groups)>=3:
            daily=defaultdict(list)
            for r in yes:daily[r['day']].append(r['ret'])
            q['equalDay']=np.mean([np.mean(v) for v in daily.values()])
            left=[(sum(x)-sum(v))/(n-len(v)) for v in daily.values()]
            q['leaveDay']=[min(left),max(left)]
        stock=defaultdict(list)
        for r in yes:stock[r['issuer']].append(r['ret'])
        if len(stock)>1:
            omit=[(sum(x)-sum(u))/(n-len(u)) for u in stock.values()]
            q['leaveStock']=[min(omit),max(omit)]
    return q


def contrast(seq,field='ret',only=True,reps=5000):
    groups=defaultdict(list)
    for r in seq:
        if not only or r['yes']:groups[r['day'],r['board']].append(r)
    records=[]
    for (t,b),sample in sorted(groups.items()):
        y=np.array([r[field] for r in sample],float)
        a=np.array([r['strong'] for r in sample],bool)
        if not a.any() or a.all():continue
        records.append((t,y,a))
    n=sum(int(a.sum()) for _,_,a in records)
    ref=sum(int((~a).sum()) for _,_,a in records)
    out=dict(events=n,other=ref,blocks=len(records),dates=len({t for t,_,_ in records}))
    if n<10 or ref<10:return out
    draw=np.zeros(reps)
    rng=np.random.default_rng(568903)
    delta=defaultdict(Counter)
    total=control=0.
    for t,y,a in records:
        j=int(a.sum())
        total+=y[a].sum()
        control+=j*y[~a].mean()
        delta[t].update(n=j,v=y[a].sum()-j*y[~a].mean())
        if reps:
            # Draw the same number of ORB names without replacement
            # separately for each calendar date and board.
            select=np.argpartition(rng.random((reps,len(y))),j-1,axis=1)[:,:j]
            r=y[select].sum(1)
            draw+=r-j*(y.sum()-r)/(len(y)-j)
    diff=(total-control)/n
    out.update(signal=total/n,reference=control/n,delta=diff,
               dayAvg=np.mean([r['v']/r['n'] for r in delta.values()]),
               positive=sum(int(r['v']>0) for r in delta.values()))
    if len(delta)>=3:
        rest=[(total-control-v['v'])/(n-v['n']) for v in delta.values()]
        out.update(leave=[min(rest),max(rest)])
    if reps:
        out.update(random=reps,higher=int((draw/n>=diff-1.e-10).sum()),
                   band=np.percentile(draw/n,[2.5,50,97.5]))
    return out

def portfolio(tickets,days,scope,capital=1.e8):
    """At 09:05 rank only by observed early volume or lagged turnover.
    The whole day's orders compete against the existing morning holdings,
    including those due for sale at this close."""
    byday=defaultdict(list)
    for f in tickets:
        a=f.record
        if scope=='strong' and a.rate<2:continue
        byday[a.t].append(f)
    holdings={}
    nav=peak=cash=capital
    stats=Counter()
    total=[]
    draw=use=0.
    begin=min([r.record.t for r in tickets],default=len(CAL))
    for t in range(begin,len(CAL)):
        limit=10-len(holdings)
        prior=cash
        if limit:
            pool=sorted(byday[t],key=lambda f: (-(f.record.rate if scope!='plain' else 0),
                                                -f.record.avg,f.record.name))
            extra=limit
            for f in pool:
                if not extra:break
                a=f.record
                if a.name in holdings:continue
                budget=min(.10*nav,prior/limit)
                q=f.fill(budget)
                if not q.ordered:continue
                extra-=1
                stats['offered']+=1
                if q.qty:
                    holdings[a.name]=(q,a)
                    cash-=q.spent*(1+FEE)
                    stats.update(n=1,partial=int(q.qty<q.ordered))
        assert len(holdings)<=10 and cash>=-.01
        use+=1-cash/nav
        marked=0.
        for name,(q,a) in list(holdings.items()):
            j=t-a.t
            price,broken=a.exits[j]
            if j==days-1 or t==len(CAL)-1:
                forced=j<days-1
                stats.update(end=int(forced),broken=int(broken))
                rate=net(q.price,price)
                total.append(rate)
                cash+=q.spent*(1+FEE)*(1+rate/100)
                del holdings[name]
            else:marked+=q.qty*price
        nav=cash+marked
        peak=max(peak,nav)
        draw=min(draw,100*(nav/peak-1))
    assert not holdings and len(total)==stats['n']
    count=len(CAL)-begin
    rec={k:stats[k] for k in ('n','end','offered','partial','broken')}
    rec.update(length=count)
    if stats['n']>=10:
        rec.update(total=100*(nav/capital-1),dd=draw,win=100*np.mean(np.asarray(total)>0),
                  avg=np.mean(total),exposure=100*use/count)
    return rec


def analyze(cohort,label,length):
    rows=[r for r in cohort if r.history==length]
    main=label in ('old','new')
    sizes=(1,3,10) if main else (10,)
    for rule,opts in settings().items():
        if rule not in ('orb','now') and (not main or length!=20):continue
        tickets=[trade(c,*opts) for c in rows]
        for h in (1,3,5,10):
            if h!=3 and rule not in ('orb','now'):continue
            usable=[f for f in tickets if len(f.record.exits)>=h]
            if not usable:continue
            for amount in sizes:
                if amount!=10 and (rule!='orb' or h!=3):continue
                meta=dict(group=label,history=length,mode=rule,budget=amount,hold=h)
                o=[order(f,amount*1.e6,h) for f in usable]
                for group in ('strong','rest','all'):
                    x=[r for r in o if group=='all' or r['strong']==(group=='strong')]
                    emit('rsOpenStats',part=group,**meta,**breadth(x))
                for k in ('ret','cash'):
                    reps=5000 if rule=='orb' and h==3 and amount==10 else 0
                    emit('rsOpenPair',basis=k,**meta,**contrast(o,k,k=='ret',reps))
            if main and rule in ('orb','now') and h in (3,5):
                for p in ('strong','plain','rank'):
                    for v in (10,100):
                        emit('rsOpenBook',group=label,history=length,mode=rule,hold=h,
                             policy=p,capital=v,**portfolio(tickets,h,p,v*1.e6))


def run():
    cohort=load()
    for h in (20,10):
        for k in ('old','new','kospi','kosdaq'):
            a=[r for r in cohort if (r.name<80)==(k=='old') and
               (k not in ('kospi','kosdaq') or r.board==int(k=='kosdaq'))]
            analyze(a,k,h)
    print('LAB_COMPLETE nh_opening',flush=True)


if __name__=='__main__':
    try:{'prepare':prepare,'run':run}[sys.argv[1]]()
    except Exception as exc:
        print('NH_BARS_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
