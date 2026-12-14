"""Q1 sizing and stops, Q2 paths, Q3 development-only choice vs retrospective envelope."""
import hashlib,json,sys
import itertools
import numpy as np
from risk_model import (Experiment,ENTRY,POLICIES,TARGETS,EXITS,OUT,BASIC,PROB,
                        DURATIONS,START,can_buy,event)
import swing_learn

HASH=hashlib.sha256()

def emit(name,v):
    def clean(r):
        if isinstance(r,dict):return {k:clean(v) for k,v in r.items()}
        if isinstance(r,(tuple,list)):return [clean(v) for v in r]
        if isinstance(r,(np.floating,float)):return round(float(r),9)
        if isinstance(r,np.integer):return int(r)
        return r
    line=json.dumps([name,clean(v)],separators=(',',':'),allow_nan=False)
    HASH.update((line+'\n').encode())
    print('RS_ROW',line,flush=True)

def rebound(bars,picks,start,end):
    # One candidate per signal x ticker. Day 20 stops have no follow-up.
    cases=[];n=broken=unresolved=last=ambiguous=0
    for t in range(start,end-19):
        for sid in picks[t]:
            if sid<0 or not can_buy(bars[t,sid],bars[t+1,sid]):continue
            n+=1
            path=bars[t+1:t+21,sid]
            a=path[:,1:5]/path[0,1]
            for k,(o,c,h,l) in enumerate(a):
                if path[k,0]!=path[0,0]:
                    unresolved+=1
                    break
                if h==l and h<.72*(a[k-1,1] if k else 1):
                    if k==19:unresolved+=1
                    continue
                action,price=event(o,h,l,.93,1.15)
                if .93<o<1.15 and l<=.93 and h>=1.15:ambiguous+=1
                if action=='target':break
                if action!='stop':continue
                if k==19:last+=1;break
                if not np.all(path[:,0]==path[0,0]):broken+=1;break
                after=a[k+1:,2]
                days=np.where(after>=1-1e-10)[0]
                gap=int(days[0])+1 if days.size else 0
                # Avoid unknown order between the low and high on the recovery day.
                bottom=a[k:k+gap if gap else 20,3].min()-1
                cases.append((k+1,price-1,gap,bottom,int(after.max()>=1.15-1e-10),
                              a[-1,1]-1,a[k:,3].min()-1))
                break
    cases=np.array(cases,float).reshape(-1,7)
    def summary(lo,hi):
        q=cases[(cases[:,0]>=lo)&(cases[:,0]<=hi)]
        if not len(q):return [0]*13
        ok=q[:,2]>0
        b=q[ok]
        return [len(q),int(ok.sum()),int(q[:,4].sum()),int((q[:,5]>0).sum()),
                np.median(q[:,0]),np.median(q[:,1]),np.median(q[:,6]),q[:,5].mean(),
                np.median(b[:,2]) if len(b) else None,np.median(b[:,3]) if len(b) else None,
                int((b[:,2]<=3).sum()),int((b[:,2]<=5).sum()),int((b[:,3]<=-.10+1e-10).sum())]
    bounds=[(1,19),(1,5),(1,1),(2,3),(4,5),(6,10),(11,15),(16,19)]
    return dict(count=[n,len(cases)+broken+last,broken,last,unresolved,ambiguous],
                stats=[summary(*ab) for ab in bounds])

def feasible(s):
    return s['dd']>=-.20 and s['cagr']>=.30

def study(e):
    def run(key,p='dev'):return e.backtest(key,p)
    # Explicit Cartesian product. 5 x 2 x 7 x 15 x 3.
    grid=['/'.join(map(str,v)) for v in itertools.product(ENTRY,(0,1),POLICIES,EXITS,TARGETS)]
    def fastest(keys,p):
        return max(keys,key=lambda k:run(k,p)['cagr'],default=None)
    def constrained(keys,p):
        return fastest([k for k in keys if run(k,p)['dd']>=-.20],p)
    pick=constrained(grid,'dev')
    probpick=constrained([k for k in grid if k.startswith('logitC/1/')],'dev')
    raw=fastest(grid,'dev')
    if not pick or not probpick:raise ValueError('no constrained candidate')
    anchor=[BASIC,PROB]
    timings=['D','wait1','wait2','wait3','wait5','wait10','none','close']
    timed=[[q.replace('/D/',f'/{rule}/') for rule in timings] for q in anchor]
    clocks=[fastest(pool,'dev') for pool in timed]
    emit('locked',[len(grid),pick,probpick,raw,*clocks])
    # No validation or evaluation metric is inspected above.
    periods=['dev','test','recent','all','post']
    for q in anchor:
        for p in ['dev','test','recent','all']:
            i,j,_=e.ledger.periods[p]
            model,sec=q.split('/')[:2]
            emit('path '+q+' '+p,rebound(e.env[0],e.picks[model,int(sec)],i,j))
    for key in [BASIC,PROB]:
        for p in ['dev','test','recent','all']:
            original=e.account('ridge/any/0/D' if key==BASIC else 'logitC/any/1/D',p)
            current=run(key,p)
            for k in ['trades','early','unknown','stop','target','dd','cagr','win','avg','exposure']:
                if abs(original[k]-current[k])>1e-7:raise ValueError('reference '+k)
    # Previous D5 result is a separate replication, outside the fixed grid.
    for sector in (0,1):
        old='logitC/any/'+str(sector)+'/D5'
        emit('legacy '+old,{p:e.account(old,p) for p in ('dev','test','recent','all')})
    print('RISK_REPLAY_OK',flush=True)
    winners={}
    for p in periods:
        top=fastest(grid,p);best=constrained(grid,p)
        eligible=[k for k in grid if run(k,p)['dd']>=-.20]
        winners[p]=[len(eligible),sum(feasible(run(k,p)) for k in grid),best,top]
    emit('envelope',winners)
    emit('meet',[[lst,sum(all(feasible(run(k,p)) for p in lst) for k in grid)] for lst in
                [('dev','test'),('test','post'),('dev','test','post','all')]])
    def details(key,p):
        v=run(key,p)
        return [v[k] for k in OUT+['cagr','ret']]
    keys=[pick,probpick,raw,*clocks,BASIC,PROB]
    for v in winners.values():keys+=v[2:]
    for q in anchor:
        keys.extend([q.replace('/D/',f'/{x}/') for x in EXITS])
        keys.extend([q.replace('/full/',f'/{x}/') for x in POLICIES])
        keys.extend([q.replace('/full/D/',f'/{s}/{x}/') for x in ['atr2','atr2c','close','score','atrscore'] for s in ['step','both','wide']])
    for model in ENTRY:
        for sec in (0,1):keys.append(f'{model}/{sec}/full/D/15')
    for group in [pick,probpick,winners['all'][2],winners['all'][3]]:
        if group:
            parts=group.split('/')
            for model in ENTRY:
                for sector in (0,1):keys.append('/'.join([model,str(sector)]+parts[2:]))
    sorted_dev=sorted([k for k in grid if run(k,'dev')['dd']>=-.20],key=lambda k:-run(k,'dev')['cagr'])[:12]
    emit('topdev',sorted_dev)
    keys.extend(sorted_dev)
    for k in dict.fromkeys(keys):
        if k:emit('sim '+k,[details(k,p) for p in periods])
    for key in dict.fromkeys([BASIC,PROB,pick,probpick,winners['all'][2],winners['all'][3]]):
        if not key:continue
        sens=[]
        for kw in [dict(slip=.001),dict(slip=.002),dict(lag=2),dict(cut=1.),dict(cut=0.)]:
            a=[]
            for p in ['test','recent','all','post']:
                v=e.backtest(key,p,**kw)
                a.append([v['cagr'] if p!='recent' else v['ret'],v['dd']])
            sens.append(a)
        emit('stress '+key,sens)
        v,curve=e.backtest(key,'all',curve=True)
        i,j,_=e.ledger.periods['all']
        months={}
        for d,x in zip(e.dates[i:j+1],curve):months[d[:6]]=round(x)
        emit('monthly '+key,months)
    print('RS_COMPLETE',HASH.hexdigest(),flush=True)

if __name__=='__main__':
    try:
        swing_learn.train(['logit'],['C'],repeat=True)
        study(Experiment())
    except Exception as exc:
        import traceback
        print('RISK_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
