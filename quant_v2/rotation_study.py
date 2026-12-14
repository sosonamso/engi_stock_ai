"""Industry lookbacks, trade value expansion and changes of rank. Aggregates only."""
from collections import defaultdict
import datetime as dt
import sys
import traceback
import numpy as np
from rotation_restore import START,FINE,END
from risk_study import emit,HASH
from risk_model import Experiment
from rank_ic import ranks,units
from extra_study import result,ci
import swing_learn

H=(5,10,20,60)
POLICY={'B':('wide','atr2c',15),'A':('step','atr2c',10),'D':('full','D',15)}
WINDOWS={'dev':(START,'20231231'),'test':('20240101','20251231'),
         'recent':('20260101',END),'post':('20240101',END),'long':(START,END),'short':(FINE,END)}
MAIN=['none']+[m+str(n) for n in H for m in ['P','PV','PR','PVR']]
CHECK=['V']+[m+str(n) for n in H for m in ['R','half','third']]
ALL=MAIN+CHECK
OUT=['ret','cagr','dd','trades','win','avg','exposure','early','unknown','life']

def centered(x):
    v=np.full(x.shape,np.nan)
    ok=np.isfinite(x)
    if ok.sum()>=20:v[ok]=(ranks(x[ok,None])[:,0]-.5)/ok.sum()-.5
    return v

def prior(bars,t,ids,side):
    if t<65 or np.any(bars[t,ids,0]!=bars[t-65,ids,0]):raise ValueError('history segment')
    close=bars[t,ids,2]
    now=np.column_stack([close/bars[t-k,ids,2]-1 for k in H])
    np.testing.assert_allclose(now[:,[0,2,3]],side[:,4:7],rtol=1e-9,atol=1e-12)
    now[:,[0,2,3]]=side[:,4:7]
    old=np.column_stack([bars[t-5,ids,2]/bars[t-5-k,ids,2]-1 for k in H])
    return now,old

def components(group,now,old,value):
    """Current universe held constant for both endpoints. Remove self before aggregation."""
    members=defaultdict(list)
    for i,g in enumerate(group):
        if g>=0:members[int(g)].append(i)
    raw=np.full((len(now),9),np.nan)
    data=np.column_stack((now,old))
    for ii in members.values():
        if len(ii)<5:continue
        for j in range(8):
            x=data[ii,j]
            raw[ii,j]=(x.sum()-x)/(len(ii)-1)
        a=value[ii]
        if np.isfinite(a).all() and np.all(a>0):
            peers=a.sum(0)-a
            raw[ii,8]=peers[:,0]/peers[:,1]-1
    p=np.column_stack([centered(x) for x in raw[:,:4].T])
    prev=np.column_stack([centered(x) for x in raw[:,4:8].T])
    delta=np.column_stack([centered(x) for x in (p-prev).T])
    return p,delta,centered(raw[:,8])

def variants(p,r,v):
    values={'none':np.zeros(len(p)),'V':np.nan_to_num(v)}
    for j,n in enumerate(H):
        price=np.nan_to_num(p[:,j])
        rise=np.nan_to_num(r[:,j])
        cash=values['V']
        bundle=dict(P=price,PV=(price+cash)/2,PR=(price+rise)/2,PVR=(price+cash+rise)/3,
                    R=rise,half=price/2,third=price/3)
        values.update({k+str(n):s for k,s in bundle.items()})
    return np.column_stack([values[k] for k in ALL])

def picks(score,ids,liq):
    return ids[np.lexsort((np.broadcast_to(-liq,score.T.shape),-score.T),axis=1)[:,:10]]

def score_matrix(lane,core,bonus,logit):
    scores=core[:,None]+bonus
    if lane=='A':
        # Baseline uses the logit blend itself, and liquidity breaks equal scores.
        # Industry variants rank the blend before applying the bonus (risk_model).
        scores[:,ALL.index('none')]=logit
    return scores

def rank_check(score,top_idx,y):
    # Already frozen picks. Unknown and unfilled slots are neutral in this simple diagnostic.
    valid=np.isfinite(y)
    if valid.sum()<50:raise ValueError('small universe')
    z=units(np.column_stack([score[valid],y[valid]]))
    corr=z[:,:-1].T@z[:,-1]
    ten=y[top_idx]
    return np.column_stack((corr,np.nan_to_num(ten,nan=0.).mean(1),np.isnan(ten).sum(1)))

def eligible(e,aux):
    bars,dates=e.env
    allocations={}
    diagnostics=defaultdict(list)
    total=defaultdict(lambda:np.zeros(6,dtype=int))
    for t,(i,sl) in e.signal.items():
        d=dates[t]
        if d<START or d>=END:continue
        v=e.rows[sl]
        ids=v[:,0].astype(int)
        side=aux[d]
        if len(side)!=len(ids):raise ValueError('alignment')
        cur,old=prior(bars,t,ids,side)
        pp=e.pred['logitC'][sl]
        logit=.5*e.rank(v[:,3])+.5*e.rank(pp[:,1]-.5*pp[:,2])
        base=e.rank(logit)
        util=e.ledger.strength[t,ids]
        liq=e.xx[sl,44]
        gate=e.eligible[t][2]
        for group in ([0,1] if d>=FINE else [0]):
            p,r,a=components(side[:,group],cur,old,side[:,2:4])
            if not group:
                np.testing.assert_allclose(v[:,2],p[:,2],equal_nan=True,atol=1e-12,rtol=0)
            valid=np.isfinite(p[:,2])
            count=[1,int(gate),len(v),int(valid.sum()),int(np.isfinite(a).sum()),len(set(side[valid,group]))]
            total[str(group)+' '+d[:4]]+=count
            if d>=FINE:total[str(group)+' short']+=count
            bonus=.25*variants(p,r,a)
            for lane,core in [('B',util),('A',base)]:
                if (group,lane) not in allocations:
                    allocations[group,lane]=np.full((len(ALL),len(dates),10),-1,dtype='int32')
                score=score_matrix(lane,core,bonus,logit)
                pos=picks(score,np.arange(len(ids)),liq)
                orders=ids[pos]
                allocations[group,lane][:,t,:]=orders
                if not group:
                    for part,flag in [('none',0),('P20',1)]:
                        ref=e.picks['utility' if lane=='B' else 'logitC',flag][t]
                        if not np.array_equal(orders[ALL.index(part)],ref):
                            print('ROT_REPLAY_FAILED',lane,part,d[:4],flush=True)
                            raise ValueError('order replay')
                if lane=='B' and gate:
                    for h in (5,10):
                        if t+h>=len(dates):continue
                        y=result(bars,t,ids,h,dates[t+h])
                        line=rank_check(score[:,:len(MAIN)],pos[:len(MAIN)],y)
                        if not group:
                            diagnostics['long',h].append(line)
                            if d>='20240101':diagnostics['post',h].append(line)
                        if d>=FINE:diagnostics['fine' if group else 'short',h].append(line)
    for k,v in sorted(total.items()):emit('cover '+k,v.tolist())
    print('ROT_REPLAY_OK',flush=True)
    return allocations,diagnostics

def summarize(diags):
    for (tag,h),rows in sorted(diags.items()):
        x=np.stack(rows)
        if not np.isfinite(x).all():raise ValueError('diagnostics')
        diff=x[:,:,:2]-x[:,0:1,:2]
        # Resample rows in batches to bound memory.
        for i,k in enumerate(MAIN):
            interval=ci(diff[:,i,:],h) if len(rows)>h else [[None,None],[None,None]]
            emit('rank '+tag+' '+str(h)+' '+k,
                 [len(rows),*x[:,i,:2].mean(0),int(x[:,i,2].sum()),*interval[0],*interval[1]])

def span(ledger,a,b):
    hit=[t for t,d in enumerate(ledger.dates) if a<=d<=b]
    i,j=hit[0],hit[-1]
    left=dt.date.fromisoformat(ledger.dates[i][:4]+'-'+ledger.dates[i][4:6]+'-'+ledger.dates[i][6:])
    right=dt.date.fromisoformat(ledger.dates[j][:4]+'-'+ledger.dates[j][4:6]+'-'+ledger.dates[j][6:])
    return i,j,365.2425/((right-left).days+1)

def choose(returns):
    good=[k for k in MAIN if returns[k]['dd']>=-.2]
    return max(good or MAIN,key=lambda k:returns[k]['cagr']),len(good)

def account(e,orders):
    ledger=e.ledger
    for tag,(a,b) in WINDOWS.items():
        ledger.periods[tag]=span(ledger,a,b)
    for yr in range(2021,2027):
        ledger.periods[str(yr)]=span(ledger,str(yr)+'0101',str(yr)+'1231')
    for yr in (2024,2025,2026):
        ledger.periods['fit'+str(yr)]=span(ledger,START,str(yr-1)+'1231')
    for who,(policy,rule,tp) in POLICY.items():
        def simulate(key,tag,**kw):
            src,period=(1,'short') if tag=='fine' else (0,tag)
            mat=orders[src,'A' if who=='D' else who][ALL.index(key)] if isinstance(key,str) else key
            start,end,_=ledger.periods[period]
            if np.any(mat[start:end]<0):raise ValueError('missing orders')
            return ledger.run(mat,e.alloc[policy],rule,tp,period,**kw)
        def report(tag,key,obj):
            emit('acct '+who+' '+tag+' '+key,[obj[z] for z in OUT])
        hist={};selected=None
        keys=ALL if who=='B' else MAIN
        for tag in [*WINDOWS,'fine']:
            results={k:simulate(k,tag) for k in keys}
            hist[tag]=results
            if tag=='dev':
                selected,ok=choose(results)
                emit('choice '+who,[selected,ok])
            for k,a in results.items():report(tag,k,a)
            if tag in ('post','long') and who=='B':
                for k in MAIN:
                    alt=[simulate(k,tag,slip=.0015),simulate(k,tag,lag=2)]
                    emit('stress '+tag+' '+k,[[a['cagr'],a['dd']] for a in alt])
        if who!='B':continue
        adaptive=orders[0,'B'][0].copy()
        for yr in range(2021,2027):
            label=str(yr)
            if yr>=2024:
                k,ok=choose({key:simulate(key,'fit'+label) for key in MAIN})
                i,j,_=ledger.periods[label]
                adaptive[i:j+1]=orders[0,'B'][ALL.index(k),i:j+1]
                emit('locked '+label,[k,ok])
            for k in MAIN:
                r=simulate(k,label)
                emit('year '+label+' '+k,[r['ret'],r['dd']])
        report('post','adaptive',simulate(adaptive,'post'))
        for k in MAIN:
            v,series=simulate(k,'post',curve=True)
            i,j,_=ledger.periods['post']
            ix=[a-i for a in range(i,j+1) if a==j or ledger.dates[a][:6]!=ledger.dates[a+1][:6]]
            emit('month '+k,(series[ix]/1e8).tolist())
    print('RS_COMPLETE',HASH.hexdigest(),flush=True)

if __name__=='__main__':
    try:
        swing_learn.train(['logit'],['C'],repeat=True)
        e=Experiment()
        with np.load('rotation_side.npz',allow_pickle=False) as data:
            orders,diags=eligible(e,data)
        summarize(diags)
        account(e,orders)
    except Exception as exc:
        print('ROT_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
