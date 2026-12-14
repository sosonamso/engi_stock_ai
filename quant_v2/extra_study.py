"""Point-in-time incremental rank and account tests. Outputs are aggregates only."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sys
import traceback
import numpy as np
import swing_data as sd
import swing_learn
from swing_sim import FEE, SLIP, tax
from risk_model import Experiment
from risk_study import emit,HASH

START='20260511'
RECENT='20260824'
HORIZONS=(5,10)
SIGNALS=('foreign','inst','flows','sales','margin','earn','both')
EMPTY=(np.nan,np.nan)
REGIMES={'A':('step','atr2c',10),'B':('wide','atr2c',15),'D':('full','D',15)}

def rank(a):
    return (sd.ic.ranks(np.asarray(a)[:,None])[:,0]-.5)/len(a)-.5

def addons(f,i,g,m):
    return dict(foreign=(f,),inst=(i,),flows=(f,i),sales=(g,),margin=(m,),earn=(g,m),both=(f,i,g,m))

def add(a,components):
    ok=np.isfinite(components).all(0)
    x=np.zeros(len(a))
    if ok.sum()>=30:
        x[ok]=np.mean([rank(z[ok]) for z in components],axis=0)
    # 80/20 rank mix, leaving unobserved additions neutral
    return rank(a)+.25*x,ok

def recent_flow(dates,t,flows,cutoff):
    for lag in range(3):
        if lag>t:break
        day=dates[t-lag]
        if day in flows and flows[day][0]<cutoff:return day,lag,flows[day][1]
    return '',-1,{}

def resolve(day,block,market,source,lookup):
    n=len(block)
    result=np.full((n,2),np.nan)
    linked=0
    for j,(code,close,shares,r20) in enumerate(block):
        if code not in source or code not in lookup or shares<=0:continue
        last,f,i,ex=source[code][:4]
        if ex!=market[j]:continue
        linked+=1
        if last==lookup[code]:
            result[j]=(f/shares,i/shares)
    return result.T,linked

def five_valid(flows,dates,end,cutoff):
    if end<4:return set()
    days=dates[end-4:end+1]
    if not all(d in flows and flows[d][0]<cutoff for d in days):return set()
    seq=[flows[d][1] for d in days]
    keep=set()
    for code in set.intersection(*(set(m) for m in seq)):
        v=[m[code] for m in seq]
        if any(r[4] is None or r[5] is None for r in v):continue
        if sum(r[4] for r in v)==v[-1][1] and sum(r[5] for r in v)==v[-1][2]:
            keep.add(code)
    return keep

def price_check(dates,side,close,flows):
    # Descriptive diagnostics only. Neighbouring prices never enter stock selection.
    stats=defaultdict(list)
    for t,d in enumerate(dates):
        if d not in flows or d<RECENT or t+2>=len(dates):continue
        pub,raw=flows[d]
        codes=[c[0] for c in side[d] if c[0] in raw and all(c[0] in close[dates[t+l]] for l in range(-2,3))]
        if len(codes)<50:continue
        x=np.array([[abs(raw[c][0]/close[dates[t+l]][c]-1) for l in range(-2,3)] for c in codes])
        stats[d[:6]].append([len(x),*np.median(x,axis=0),*(x[:,2,None]<=[0,.005,.01,.02,.05]).mean(axis=0)])
    for mo,vs in sorted(stats.items()):
        emit('quote '+mo,[len(vs),*np.mean(vs,axis=0)])

def result(bars,t,ids,h,exit_day):
    a=bars[t,ids]
    b=bars[t+1,ids]
    c=bars[t+h,ids]
    buy=(a[:,0]==b[:,0]) & (b[:,5]>0)&(b[:,1]>0)&(b[:,1]<=1.28*a[:,2])
    valid=buy&(a[:,0]==c[:,0])&(c[:,2]>0)
    gross=c[:,2]/b[:,1]
    net=gross*(1-SLIP)*(1-FEE-tax(exit_day))/((1+SLIP)*(1+FEE))-1
    return np.where(valid,net,np.nan)

def pair(a,b,y,liq,valid):
    # Freeze both lists before evaluating execution and subsequent quote continuity.
    ix=np.flatnonzero(valid)
    if len(ix)<30:return
    u=ix[np.lexsort((-liq[ix],-a[ix]))[:10]]
    v=ix[np.lexsort((-liq[ix],-b[ix]))[:10]]
    j=ix[np.isfinite(y[ix])]
    if len(j)<25:return
    z=sd.ic.units(np.column_stack([a[j],b[j],y[j]]))
    if not np.isfinite(z).all():return
    score=z[:,:2].T@z[:,2]
    # Equal slots, spare cash on non-entry or missing terminal price, disclose counts.
    ab=np.nan_to_num(y[np.stack((u,v))],nan=0.)
    return [len(ix),len(j),*score,*ab.mean(axis=1),len(set(u)&set(v)),
            np.isnan(y[u]).sum(),np.isnan(y[v]).sum()]

def ci(x,h):
    # Circular calendar blocks keep adjacent overlapping observations together.
    n=len(x)
    rng=np.random.default_rng(818612)
    begin=rng.integers(0,n,size=(4000,(n+h-1)//h,1))
    idx=((begin+np.arange(h))%n).reshape(4000,-1)[:,:n]
    return np.quantile(x[idx].mean(axis=1),[.025,.975],axis=0).T.tolist()

def aggregate(metric):
    for (who,key,h),byday in sorted(metric.items()):
        n=len(byday)
        if n<10:continue
        days=sorted(byday)
        x=np.array([byday[d] for d in days])
        diff=x[:,[3,5]]-x[:,[2,4]]
        blocks=ci(diff,h) if n>h else [[None,None],[None,None]]
        blocks2=ci(diff,h*2) if n>h*2 else [[None,None],[None,None]]
        payload=[days[0],days[-1],n,x[:,:2].sum(0).tolist(),x[:,2:7].mean(0).tolist(),
                 x[:,7:].sum(0).tolist(),blocks,blocks2,(diff>0).sum(0).tolist()]
        emit('pair '+who+' '+key+' '+str(h),payload)
        if h==10 and who=='A' and key in ('industry','flows','earn','both','fineboth'):
            for mo in sorted({d[:6] for d in days}):
                loc=np.array([d.startswith(mo) for d in days])
                emit('monthly '+key+' '+mo,[int(loc.sum()),*diff[loc].mean(0)])

def run(e):
    sector,audit,flows,funds=json.loads(Path('public_inputs.json').read_text())
    emit('reference',audit)
    side=dict(json.loads(line) for line in Path('extra_side.jsonl').read_text().splitlines())
    bars,dates=e.env
    close={d:{row[0]:row[1] for row in v} for d,v in side.items()}
    price_check(dates,side,close,flows)
    good=defaultdict(lambda:np.zeros(5,dtype=int))
    out=defaultdict(dict)
    cover=defaultdict(lambda:np.zeros(13,dtype=int))
    lagcount=defaultdict(int)
    orders=defaultdict(lambda:np.full((len(dates),10),-1,dtype='int32'))
    for t,(i,sl) in e.signal.items():
        d=dates[t]
        if d<START or t+1>=len(dates):continue
        v=e.rows[sl]
        ids=v[:,0].astype(int)
        block=side[d]
        codes=[c[0] for c in block]
        n=len(ids)
        if n!=len(block) or len(set(codes))!=n:raise ValueError('codes')
        cutoff=dates[t+1]+'083000'
        fd,age,flow=recent_flow(dates,t,flows,cutoff)
        (foreign,inst),linked=resolve(d,block,v[:,1],flow,close.get(fd,{}))
        pub=max((stamp for stamp in funds if stamp<cutoff),default='')
        book=funds.get(pub,{})
        sales,margin=np.asarray([book.get(k,EMPTY)[:2] for k in codes]).T
        aux=addons(foreign,inst,sales,margin)
        if d>=RECENT:
            verified=five_valid(flows,dates,t-age,cutoff) if age>=0 else set()
            alt=np.full((2,n),np.nan)
            for j,(code,price,shares,ret) in enumerate(block):
                if code in verified and code in close[fd] and flow[code][3]==v[j,1] and shares>0:
                    if abs(flow[code][0]/close[fd][code]-1)<=.02:
                        alt[:,j]=np.asarray(flow[code][1:3])/shares
            altvalid=np.isfinite(alt[0])
            allvalid=altvalid&np.isfinite(sales)
            good[d[:6]]+=[1,n,altvalid.sum(),allvalid.sum(),int(allvalid.sum()>=30)]
            aux.update(verifyforeign=(alt[0],),verifyinst=(alt[1],),verifyflows=tuple(alt),
                       verifyboth=(*alt,sales,margin))
            # Same-day market-wide agreement protects against a mismatched source date.
            if np.isfinite(foreign).sum()<.80*n:
                strict=np.full(n,np.nan)
                aux.update(cleanflows=(strict,strict),cleanboth=(strict,strict,sales,margin))
            else:
                aux.update(cleanflows=(foreign,inst),cleanboth=(foreign,inst,sales,margin))
        keys=[(int(m),c.encode()) for c,m in zip(codes,v[:,1])]
        # One dated issue-code snapshot. No ex-post membership or price reconstitution.
        gross=np.array([r[3] for r in block])
        fine=sd.industry(keys,dict.fromkeys(keys,'x'),{c:('x',sector[c]) for c in codes if c in sector},
                         np.column_stack((gross,gross,gross)))
        old=v[:,2]
        fok=np.isfinite(foreign)
        eok=np.isfinite(sales)
        both=fok&eok
        if d>=RECENT:lagcount[age]+=1
        row=np.array([1,n,np.isfinite(old).sum(),np.isfinite(fine).sum(),(np.isfinite(old)&np.isfinite(fine)).sum(),
                      linked,fok.sum(),eok.sum(),both.sum(),int(e.eligible[t][2]),sum(c in sector for c in codes),
                      sum(c in book and book[c][2]=='20260930' for c in codes),int(both.sum()>=30)])
        for p in ['full',d[:6]]+(['recent'] if d>=RECENT else []):cover[p]+=row
        pp=e.pred['logitC'][sl]
        blend=.5*e.rank(v[:,3])+.5*e.rank(pp[:,1]-.5*pp[:,2])
        base=e.rank(blend)
        util=e.ledger.strength[t,ids]
        liq=e.xx[sl,44]
        returns={h:result(bars,t,ids,h,dates[t+h]) for h in HORIZONS if t+h<len(dates)}
        for who,plain in [('A',base),('B',util)]:
            oldsc=plain+.25*np.nan_to_num(old)
            newsc=plain+.25*np.nan_to_num(fine)
            ref=oldsc if who=='A' else plain
            plain_score=blend if who=='A' else plain
            cases={'base':ref,'fine':newsc,'old':oldsc,'plain':plain_score}
            tests={'industry':(oldsc,newsc,np.ones(n,bool)),
                   'shared':(oldsc,newsc,np.isfinite(old)&np.isfinite(fine)),
                   'plainfine':(plain_score,newsc,np.ones(n,bool))}
            if d>=RECENT:
                for name,features in aux.items():
                    score,valid=add(ref,features)
                    cases[name]=score
                    tests[name]=(ref,score,valid)
                cases['fineboth'],valid=add(newsc,aux['both'])
                tests['fineboth']=(newsc,cases['fineboth'],valid)
                tests['allin']=(ref,cases['fineboth'],valid)
                for name in ('foreign','inst','flows','earn','both'):
                    sc,_=add(ref,tuple(np.where(both,x,np.nan) for x in aux[name]))
                    tests['joint'+name]=(ref,sc,both)
            for name,score in cases.items():
                orders[who,name][t]=ids[np.lexsort((-liq,-score))[:10]]
            original=e.picks[('logitC',1) if who=='A' else ('utility',0)][t]
            if not np.array_equal(orders[who,'base'][t],original):raise ValueError('replay')
            if who=='B' and not e.eligible[t][2]:continue
            for name,(a,b,valid) in tests.items():
                for h,y in returns.items():
                    r=pair(a,b,y,liq,valid)
                    if r is not None:out[who,name,h][d]=r
    for key,vec in sorted(cover.items()):emit('cover '+key,vec.tolist())
    emit('ages',dict(lagcount))
    for mo,counts in sorted(good.items()):emit('verified '+mo,counts.tolist())
    print('EXTRA_REPLAY_OK',flush=True)
    aggregate(out)
    for tag,start in [('full',START),('recent',RECENT)]:
        lo=next(i for i,d in enumerate(dates) if d>=start)
        e.ledger.periods[tag]=(lo,len(dates)-1,1.)
        for strategy,(policy,rule,tp) in REGIMES.items():
            for (who,key),picks in sorted(orders.items()):
                if who!=('B' if strategy=='B' else 'A'):continue
                if tag=='full' and key not in ('base','fine','old','plain'):continue
                if np.any(picks[lo:-1]<0):raise ValueError('orders start')
                a=e.ledger.run(picks,e.alloc[policy],rule,tp,tag)
                emit('nav '+strategy+' '+tag+' '+key,
                     [a[z] for z in ('ret','dd','trades','win','exposure','early','unknown')])
    print('RS_COMPLETE',HASH.hexdigest(),flush=True)

if __name__=='__main__':
    try:
        swing_learn.train(['logit'],['C'],repeat=True)
        run(Experiment())
    except Exception as exc:
        print('EXTRA_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
