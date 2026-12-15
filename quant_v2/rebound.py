"""Research only. Aggregate output, frozen pre-2026 baseline, no orders or writes."""
from collections import defaultdict, Counter
from datetime import date
import json, math, traceback
import numpy as np
from score_audit import main, horizon, s, b
from chart_data import flows, investor_input

H=(1,2,3,5,7,10)
FEE=.00015
def emit(tag,*fields,values):
    print('RB',tag,*fields,json.dumps([round(float(x),5) if np.isfinite(x) else None for x in values],allow_nan=False,separators=(',',':')),flush=True)

def portfolio(stream,start,end,mode='base',life=5,slots=2,slip=.0005,cut=.3,lag=1,limit=1.28,fail_day=None):
    """Signal list is constructed at close. Entries precede all sales. No intraday recycling."""
    cash=nav=peak=1e8;dd=0.;lots={};returns=[];extra=[];frozen=busy=0
    curve=[];active=[];returns_by_day=[]
    for t in range(start,end+1):
        d,px,_,_=stream[t]
        if t>=start+lag and len(lots)<10:
            _,quotes,primary,picks=stream[t-lag]
            prior=stream[t-1][1]
            candidates=primary
            is_extra=False
            if not primary and mode!='base':
                candidates=picks.get(mode,[])
                is_extra=True
            room=slots-sum(p['extra'] for p in lots.values())
            slot=min(.1*nav,cash/(10-len(lots)))
            for k,stop in candidates:
                if len(lots)==10 or (is_extra and room<=0):break
                if k in lots:continue
                p=px.get(k);y=prior.get(k)
                if not p or not y or not quotes.get(k) or p[0]!=quotes[k][0] or p[0]!=y[0] or not 0<p[1]<=(limit if is_extra else 1.28)*y[2]:continue
                unit=p[5]*(1+slip)*(1+FEE)
                qty=math.floor(min(slot,cash)/unit)
                if qty<1:continue
                cash-=qty*unit
                lots[k]=dict(segment=p[0],basis=p[1],initial=p[5]*qty,cost=unit*qty,mark=1.,
                    pending=False,age=0,extra=is_extra,stop=stop,broken=False)
                if is_extra:room-=1
        assert cash>=-.01 and len(lots)<=10
        busy+=1-cash/nav
        active.append(sum(p['extra'] for p in lots.values()))
        for k,p in list(lots.items()):
            row=px.get(k);p['age']+=1
            p['broken'] |= not row or row[0]!=p['segment']
            amt=None
            if p['broken']:
                if p['age']>=20 or t==end:
                    amt=p['initial']*p['mark']*(1-cut)*(1-s.tax(d)-FEE-slip)
                    frozen+=1
            else:
                op,cl,hi,lo=[x/p['basis'] for x in row[1:5]]
                price=None
                if not (hi==lo and hi<.72*p['mark'] and t!=end):
                    if p['extra']:
                        if p['age']>=life or t==end:price=cl
                    elif p['pending']:price=op
                    elif hi>=1.15-1e-10:price=max(op,1.15)
                    elif p['age']>=20 or t==end:price=cl
                    elif cl<=1-p['stop']+1e-10 or (p['age']==fail_day and cl<1):p['pending']=True
                if price is not None:amt=p['initial']*price*(1-slip)*(1-FEE-s.tax(d))
                p['mark']=cl
            if amt is not None:
                cash+=amt
                ret=amt/p['cost']-1;returns.append(ret)
                if p['extra']:extra.append(ret)
                del lots[k]
        old=nav
        nav=cash+sum(p['initial']*p['mark'] for p in lots.values())
        returns_by_day.append(nav/old-1)
        peak=max(peak,nav);dd=min(dd,nav/peak-1)
        curve.append(nav)
    assert not lots and nav>0
    elapsed=(date.fromisoformat(stream[end][0])-date.fromisoformat(stream[start][0])).days
    stats=[100*(nav/1e8-1),100*((nav/1e8)**(365.25/elapsed)-1),100*dd,len(returns),len(extra),
           100*np.mean(extra) if extra else np.nan,100*min(extra) if extra else np.nan,
           100*busy/len(curve),frozen,100*min(returns_by_day)]
    return stats,np.array(returns_by_day)

def blocks(a,t):
    # Fixed calendar blocks, bootstrap the ratio of event-day sums to event-day counts.
    good=np.isfinite(a)
    if not good.any():return [0,np.nan,np.nan]
    ids=np.unique(np.asarray(t)[good]//20,return_inverse=True)[1]
    count=np.bincount(ids);total=np.bincount(ids,weights=a[good])
    n=len(count)
    if n<5:return [n,np.nan,np.nan]
    rng=np.random.default_rng(20261214)
    j=rng.integers(0,n,size=(4000,n))
    return [n,*np.percentile(total[j].sum(1)/count[j].sum(1),[2.5,97.5])]

def mean(x):
    a=np.asarray(x)
    return np.nanmean(a) if np.isfinite(a).any() else np.nan

def report(tag,events,split):
    if not events:return
    for j,h in enumerate(H):
        days=[];t=[];raw=[];ex=[];paired=[];ctrl=[];sizes=[]
        for i,v,others,market in events:
            y=v[:,j];y=y[np.isfinite(y)]
            if not len(y):continue
            raw.extend(y);days.append(y.mean());t.append(i);sizes.append(len(y))
            ex.append(y.mean()-market[j])
            paired.append(y.mean()-others[j]);ctrl.append(others[j])
        if len(raw)<5:continue
        a=np.array(raw);x=np.array(days);p=np.array(paired)
        emit('event',split,tag,h,values=[len(a),len(x),a.mean(),np.median(a),100*(a>0).mean(),
             100*(a<=-5).mean(),a.min(),x.mean(),mean(ex),np.isfinite(p).sum(),mean(ctrl),mean(p),
             mean(sorted(days)[:-2]),100*sum(sorted(sizes)[-2:])/len(a),*blocks(p,t),*blocks(x,t)[1:]])

class Study:
    def __init__(self):
        self.stream=[];self.events=defaultdict(list);self.prev={};self.last={};self.breadth=[]
        self.reason=defaultdict(Counter);self.dates=[];self.reg=None;self.prev_ref=None
    def load(self,store,key):
        # Only use the dated historical extract, never call the broker.
        days=sorted(investor_input.DATES)
        self.flow=flows(store,key,days)
        if not self.flow.get(days[-1]):raise ValueError('missing flows')
    def observe(self,q,ref,raw,m,ranks,score):
        d,px,keys,x,_=q[0];n=len(keys);t=len(self.stream);self.dates.append(d)
        bucket=np.searchsorted(ref['edges'],raw)
        old=np.array([self.prev.get(k,(np.nan,-1)) for k in keys])
        prior=old[:,0]>=90;hi=score>=90;gap=prior&~np.isfinite(score)
        fresh=hi&np.array([t-self.last.get(k,-100)>20 for k in keys])
        for i in np.flatnonzero(hi):self.last[keys[i]]=t
        br=(x[:,20]>0).mean()
        before=self.breadth[-1] if t else br
        rising=br>before
        crash=t>=3 and min(self.breadth[-3:])<.20
        bounce=crash and br-before>=.05
        self.breadth.append(br)
        pool='recent' if d>='20260101' else 'early'
        for label in ['pool',pool]:
            r=self.reason[label]
            r['prev']+=sum(v[0]>=90 for v in self.prev.values());r['eligible']+=prior.sum()
            r['prior_days']+=prior.any();r['gap']+=gap.sum();r['days']+=gap.any()
            r['up']+=gap.sum()*rising;r['bounce']+=gap.sum()*bounce
            r['same']+=(prior&hi).sum()
            r['down']+=(prior&np.isfinite(score)&(score<90)).sum()
            for i in np.flatnonzero(gap):
                bkt=bucket[i];ob=int(old[i,1]);cnt,nd=ref['counts'].get(f'{m}-{bkt}',(0,0))
                r['both' if cnt<100 and nd<40 else 'count' if cnt<100 else 'sessions']+=1
                r['regime']+=int(m!=self.reg)
                r['higher']+=int(bkt>ob);r['lower']+=int(bkt<ob)
                r['top']+=int(bkt==10)
                r['year']+=int(ref is not self.prev_ref)
                # Hold one coordinate fixed and ask whether the cell would be empty.
                a=f'{self.reg}-{bkt}' not in ref['stats']
                c=f'{m}-{ob}' not in ref['stats']
                r['either' if a and c else 'bucketOnly' if a else 'regOnly' if c else 'joint']+=1
        self.prev=dict(zip(keys,zip(score,bucket)));self.reg=m;self.prev_ref=ref
        primary=[(keys[i],np.clip(2*x[i,32],.04,.12)) for i in np.argsort(ranks)[:10]] if m>=3 else []
        picks={}
        self.stream.append((d,px,primary,picks))
        if not (prior.any() or hi.any() or bounce):return
        mat=np.column_stack([horizon(q,h) for h in H])
        market=np.array([mean(v) for v in mat.T])
        def add(tag,mask,control,order='rank'):
            ii=np.flatnonzero(mask)
            if not len(ii):return
            if order=='liquid':ii=ii[np.argsort(-x[ii,44],kind='stable')]
            else:ii=ii[np.argsort(ranks[ii])]
            picks[tag]=[(keys[i],0.) for i in ii[:10]]
            baseline=np.array([mean(v) for v in mat[control&~mask].T])
            self.events[tag].append((t,mat[ii],baseline,market))
        allstocks=np.ones(n,bool)
        add('high',hi,allstocks)
        add('fresh',fresh,hi)
        add('gap',gap,prior)
        add('gapLiquid',gap,prior,'liquid')
        add('gapTop',gap&(bucket==10),prior)
        add('gapRank',gap&(ranks<=10),prior)
        add('gapLow',gap&(ranks>10),prior)
        add('gapOnly',gap,~np.isfinite(score))
        add('newHigh',hi&~prior,hi)
        add('gapLess',gap&~(x[:,0]>0),prior)
        add('gapGreen',gap&(x[:,0]>0),prior)
        add('priorTop',prior&(ranks<=10),prior)
        add('gapUp',gap&(bucket>old[:,1]),prior)
        add('noHighGap',~prior&~np.isfinite(score),allstocks)
        add('gapRising',gap&rising,prior)
        add('persist',prior&hi,prior)
        add('drop',prior&(old[:,0]-score>=10),prior)
        add('rebound',hi&bounce,hi)
        add('lift',hi&rising,hi)
        add('weak',hi&~rising,hi)
        add('afterBounce',prior&bounce,allstocks)
        add('afterLift',prior&rising,allstocks)
        add('afterWeak',prior&~rising,allstocks)
        add('marketTop', (ranks<=10)&bounce,allstocks)
        add('noGapLift',prior&~gap&rising,allstocks)
        add('deep',hi&(br<.2),allstocks)
        add('red',hi&(x[:,0]<0),hi)
        add('green',hi&(x[:,0]>0),hi)
        if t<3 or d<'20230101':return
        for lag in (1,0):
            f=self.flow.get(self.dates[t-lag],{})
            g=self.flow.get(self.dates[t-lag-1],{})
            pair=np.full((n,4),np.nan)
            for i in np.flatnonzero(hi|prior):
                k=keys[i];code=k[1].decode()
                if code in f and code in g:
                    a=self.stream[t-lag-1][1].get(k)
                    if a and a[0]==px[k][0]:pair[i]=[*f[code],*g[code]]
            ff,ins,pf,pi=pair.T
            foreign=(ff>0)&(pf<=0);inst=(ins>0)&(pi<=0)
            turn=foreign|inst;both=(ff>0)&(ins>0);valid=np.isfinite(ff)
            for name,flag in [('foreign',foreign),('inst',inst),('turn',turn),('buyBoth',both),
                              ('sumTurn',(ff+ins>0)&(pf+pi<=0)),('noTurn',~turn)]:
                add(name+str(lag),hi&valid&flag,hi&valid)
            add('gapTurn'+str(lag),gap&valid&turn,gap&valid)
            add('liftTurn'+str(lag),hi&valid&turn&rising,hi&valid&rising)
            add('priorTurn'+str(lag),prior&valid&turn,prior&valid)
    def finish(self,final):
        self.stream.append((final[0],final[1],[],{}))
        print('RB_END',self.stream[0][0],final[0],len(self.stream))
        reasons='prev eligible prior_days same down gap days count sessions both regime higher lower top year bucketOnly regOnly either joint up bounce'.split()
        for label,r in self.reason.items():emit('reason',label,values=[r[k] for k in reasons])
        for tag,events in self.events.items():
            if tag=='gapLiquid':continue
            for period,lo,hi in [('pool','2022','2027'),('early','2022','2026'),('recent','2026','2027')]:
                report(tag,[e for e in events if lo<=self.dates[e[0]]<hi],period)
        windows={'pool':('2022','2027'),'early':('2022','2026'),'recent':('2026','2027'),
                 'check':('2024','20261212')}
        for year in range(2022,2026):windows[str(year)]=(str(year),str(year+1))
        modes=['base','high','fresh','gap','gapLiquid','persist','drop','rebound','lift','weak',
               'afterBounce','afterLift','afterWeak','marketTop','noGapLift','gapRank','gapLow','priorTop','foreign1','inst1','turn1','liftTurn1','priorTurn1','buyBoth1']
        for window,(lo,hi) in windows.items():
            ix=[i for i,z in enumerate(self.stream) if lo<=z[0]<hi]
            if not ix:continue
            start,end=ix[0],ix[-1]
            for mode in modes:
                if window=='check' and mode!='base':continue
                for h in ([5] if mode=='base' or window.isdigit() else H):
                    stats,daily=portfolio(self.stream,start,end,mode,h)
                    if mode=='base':base=daily
                    if window in ('pool','early','recent') and h==5:
                        log=np.log1p(daily)-np.log1p(base)
                        chunks=np.add.reduceat(log,np.arange(0,len(log),20))
                        # Multiplicative wealth relative to the baseline, without best two blocks.
                        emit('contrib',window,mode,values=[100*np.expm1(log.sum()),100*np.expm1(np.sort(chunks)[:-2].sum()),
                             100*np.expm1(chunks.min()),100*np.expm1(chunks.max()),sum(np.abs(chunks)>1e-5)])
                    emit('account',window,mode,h,values=stats)
            if window not in ('pool','recent'):continue
            for test,kwargs in [('slip',dict(slip=.0015)),('delay',dict(lag=2)),('loss',dict(cut=1)),
                                ('slot',dict(slots=1)),('cap',dict(limit=1.03))]:
                for mode in modes:
                    stats,_=portfolio(self.stream,start,end,mode,5,**kwargs)
                    emit('stress',window,test,mode,values=stats)

if __name__=='__main__':
    try:main(Study())
    except Exception as exc:
        print('RB_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
