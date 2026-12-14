"""Annual walk-forward B versus B plus 20 lagged flow factors. No live service access."""
import csv
from collections import Counter
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import traceback
import numpy as np

import rank_ic as ic
import risk_model
from score10 import percentiles

D=hashlib.sha256()
NAMES=['B','B20','Mix','Foreign','Institution','Program','Joint']
SINGLE=[f'X{i:02}' for i in range(1,21)]
WINDOWS={'all':('20240101','20261211'),'early':('20240101','20251231'),
         **{str(y):(str(y)+'0101',str(y)+'1231') for y in (2024,2025,2026)}}
METRICS='cagr ret dd trades win avg life exposure early stop target unknown final worst'.split()


def emit(label,data):
    def cast(x):
        if isinstance(x,(np.integer,int)):return int(x)
        if isinstance(x,(np.floating,float)):return round(float(x),9) if np.isfinite(x) else None
        if isinstance(x,(list,tuple,np.ndarray)):return [cast(z) for z in x]
        if isinstance(x,dict):return {k:cast(v) for k,v in x.items()}
        return x
    row=json.dumps([label,cast(data)],separators=(',',':'),allow_nan=False)
    D.update((row+'\n').encode())
    print('INV20_RESULT',row,flush=True)


def ratios(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b>0)


def raw_factors(v,ret):
    """v is security x 20 consecutive sessions x [volume, foreign, institutional, program]."""
    if v.shape!=(len(ret),20,4) or not np.isfinite(v).all() or (v[:,:,0]<=0).any():
        raise ValueError('factor data')
    vol,x=v[:,:,:1],v[:,:,1:]
    def pressure(w):
        return x[:,w,:].sum(1)/vol[:,w,:].sum(1)
    five=pressure(slice(-5,None))
    previous=pressure(slice(-10,-5))
    signs=np.sign(x)
    base=np.stack([pressure(slice(-1,None)),five,pressure(slice(None)),five-previous,
                   signs[:,-5:].mean(1),ratios(x.sum(1),np.abs(x).sum(1))],axis=2)
    def together(y):
        return (y>0).all(2).mean(1)-(y<0).all(2).mean(1)
    return np.column_stack([base.reshape(len(v),18),together(signs[:,-5:,:2]),
                            together(signs)/(1+np.abs(ret)/.10)])


def lagged(t,sids,bars,flows,lag):
    end=t-lag
    z=np.zeros((len(sids),20))
    if lag<1:raise ValueError('forbid same-close input')
    if end<20:return z,np.zeros(len(sids),bool)
    batch=flows[end-19:end+1,sids,:].transpose(1,0,2)
    valid=(np.isfinite(batch).all((1,2)) & (batch[:,:,0]>0).all(1)
           & (bars[end-20,sids,0]==bars[t,sids,0]) & (bars[end-20,sids,2]>0)
           & (bars[end,sids,2]>0))
    if valid.sum()>=30:
        ids=sids[valid]
        ret=bars[end,ids,2]/bars[end-20,ids,2]-1
        z[valid]=percentiles(raw_factors(batch[valid],ret))
    else:
        valid[:]=False
    return z,valid


def basis(x,m):
    return np.column_stack([x,x*x,x*x*x,x*(2*m[0]-1),x*(2*m[1]-1)])


def inputs():
    f=dict(np.load('inv-features.npz',allow_pickle=False))
    bars=np.load('inv-bars.npy',mmap_mode='r')
    days=f['dates'].tolist()
    dx={d:i for i,d in enumerate(days)}
    codes={}
    for i,c in enumerate(f['codes']):
        codes.setdefault(c,[]).append(i)
    flows=np.full((*bars.shape[:2],4),np.nan)
    with open('inv-flow.csv',newline='') as file:
        for code,day,v,a,b,p in csv.reader(file):
            t=dx[day]
            for s in codes[code]:
                if np.isfinite(bars[t,s,0]):
                    if np.isfinite(flows[t,s,0]):raise ValueError('duplicate')
                    flows[t,s]=(float(v),float(a),float(b),float(p))
    return f,bars,flows


def forward(bars,t,sid,h):
    if t+h>=len(bars):return np.full(len(sid),np.nan)
    op=bars[t+1,sid,1]
    mask=(bars[t,sid,0]==bars[t+h,sid,0]) & (op>0)
    return np.where(mask,bars[t+h,sid,2]/op-1,np.nan)


def annual(gram,rhs):
    # Identical original block penalty. Flow block has its own scale and shorter history.
    ridge=.03*np.trace(gram[:250,:250])/250
    flow=.03*np.trace(gram[250:,250:])/100
    if min(ridge,flow)<=0:raise ValueError('training mass')
    reg=gram+np.diag(np.repeat([ridge,flow],[250,100]))
    return np.linalg.solve(reg[:250,:250],rhs[:250]),np.linalg.solve(reg,rhs)


def build(f,bars,flows,lag,observer=None):
    dates=f['dates'].tolist()
    gram=np.zeros((350,350));rhs=np.zeros(350)
    gram[:250,:250]=f['gram'];rhs[:250]=f['rhs']
    keys=NAMES+SINGLE if lag==1 else ['B','B20','Mix']
    picks={k:np.full((len(dates),10),-1,dtype='int32') for k in keys}
    atr=np.zeros(bars.shape[:2]);cap=(f['breadth'][:,0]>=.5).astype(float)
    sample=Counter()
    corrs={5:[],10:[],20:[]}
    rank_perf={5:[],10:[],20:[]}
    min_date='20230101'
    start=next(i for i,d in enumerate(dates) if d>=min_date)
    limits=0
    for year in ('2024','2025','2026'):
        # Only observations with all 20 subsequent sessions in the past can enter this fit.
        while start<len(dates) and f['end'][start]<year+'0101':
            t=start
            if t+20>=len(dates) or f['end'][t]!=dates[t+20]:raise ValueError('label cutoff')
            sl=slice(*f['ptr'][t:t+2])
            sid=f['sid'][sl]
            y=f['y'][sl]
            keep=np.isfinite(y)
            z,ok=lagged(t,sid,bars,flows,lag)
            a=basis(f['x'][sl].astype(float),f['breadth'][t])
            b=basis(z,f['breadth'][t])
            if ok.any():b[ok]-=b[ok].mean(0)
            x=np.column_stack([a,b])[keep]
            x-=x.mean(0)
            if len(x)<100:raise ValueError('small day')
            gram+=x.T@x/len(x)
            rhs+=x.T@(y[keep]-y[keep].mean())/len(x)
            start+=1
            limits+=1
        w,u=annual(gram,rhs)
        emit('fit '+str(lag)+' '+year,[limits,dates[start-1],str(f['end'][start-1])])
        for t,d in enumerate(dates):
            if d[:4]!=year:continue
            sl=slice(*f['ptr'][t:t+2])
            sid=f['sid'][sl]
            atr[t,sid]=f['atr'][sl]
            a=basis(f['x'][sl].astype(float),f['breadth'][t])
            z,ok=lagged(t,sid,bars,flows,lag)
            b=basis(z,f['breadth'][t])
            if ok.any(): b[ok]-=b[ok].mean(0)
            score=a@w
            combined=a@u[:250]+b@u[250:]
            if not np.isfinite(combined).all():raise ValueError('scores')
            r=percentiles(score[:,None])[:,0]
            if observer is not None:
                observer(t,sid,r,z[:,0],ok,f['liquid'][sl])
            all_scores=[score,combined,.8*r+.2*z.mean(1)]
            if lag==1:
                all_scores.extend(.8*r+.2*z[:,i:j].mean(1) for i,j in [(0,6),(6,12),(12,18),(18,20)])
                all_scores.extend(.8*r+.2*z[:,i] for i in range(20))
            if len(all_scores)!=len(keys):raise ValueError('configs')
            chosen=[]
            for k,val in zip(keys,all_scores):
                top=np.lexsort((-f['liquid'][sl],-val))[:10]
                picks[k][t]=sid[top]
                if k in NAMES[:3]:chosen.append(top)
            sample.update(days=1,rows=len(sid),valid=int(ok.sum()),gate=int(cap[t]),
                          covered_B=int(ok[chosen[0]].sum()),overlap=len(set(chosen[0])&set(chosen[1])))
            if lag==1:
                for h in corrs:
                    ret=forward(bars,t,sid,h)
                    joint=np.isfinite(ret)&ok
                    if joint.sum()<50:continue
                    aa=ic.units(np.column_stack([z[joint],score[joint],combined[joint],ret[joint]]))
                    corrs[h].append(aa[:,:-1].T@aa[:,-1])
                    if cap[t]:
                        rank_perf[h].append([np.nan_to_num(ret[top]).mean() for top in chosen])
    emit('sample '+str(lag),dict(sample))
    if lag==1:
        for h,v in corrs.items():
            arr=np.asarray(v)
            mu,se,t,_=ic.hac(arr,h)
            emit('ic '+str(h),[len(v),mu,t,np.mean(rank_perf[h],axis=0)])
    return picks,atr,cap


def periods(ledger):
    for tag,(a,b) in WINDOWS.items():
        ix=[i for i,d in enumerate(ledger.dates) if a<=d<=b]
        first,last=ix[0],ix[-1]
        parse=lambda d:dt.datetime.strptime(d,'%Y%m%d')
        n=(parse(ledger.dates[last])-parse(ledger.dates[first])).days+1
        ledger.periods[tag]=(first,last,365.2425/n)


def summarize(f,bars,flows,lag):
    orders,atr,cap=build(f,bars,flows,lag)
    dates=f['dates'].tolist()
    account=risk_model.Ledger(bars,dates,atr,atr)
    periods(account)
    i,j,_=account.periods['all']
    ends=[t-i for t in range(i,j+1) if t==j or dates[t][:6]!=dates[t+1][:6]]
    if lag==1:emit('months',[dates[i+t][:6] for t in ends])
    for k,order in orders.items():
        if np.any(order[i:j+1]<0):raise ValueError('missing orders')
        def replay(window,**kw):
            return account.run(order,(cap,0.),'atr2c',15,window,curve=True,**kw)
        results={}
        for tag in WINDOWS:
            obs,curve=replay(tag)
            results[tag]=[obs[m] for m in METRICS]
            if tag=='all':
                if k in NAMES:emit('nav '+str(lag)+' '+k,curve[ends]/1e8)
                if k=='B' and (obs['trades']!=327 or abs(obs['cagr']-.2820)>.0001 or abs(obs['dd']+.1914)>.0001):
                    emit('replay_issue',results[tag])
                    raise ValueError('baseline reproduction')
        stress=[]
        for kwargs in [dict(slip=.0015),dict(cut=1.),dict(lag=2)]:
            obs,_=replay('all',**kwargs)
            stress.extend((obs['cagr'],obs['dd']))
        emit('pnl '+str(lag)+' '+k,[results,stress])


def main():
    f,bars,flows=inputs()
    emit('metrics',METRICS)
    for lag in (1,2):
        summarize(f,bars,flows,lag)
    print('INV20_HASH',D.hexdigest())


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('I20_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
