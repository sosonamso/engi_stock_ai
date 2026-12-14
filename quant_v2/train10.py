"""Expanding-window training for next-open to tenth-close cross-sectional ranking."""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import os
import sys
import numpy as np

import factors
import rank_ic as ic
import score10 as sc
from vault import Draft


LIMITS=(4,8,12,20,50)
PENALTIES=(.03,.30)
CONFIGS=[(kind,k,p) for kind in sc.FAMILIES for k in LIMITS for p in PENALTIES]
BENCH=('low_f15','high_f12','six_posthoc','all50')
CUT=.85
INNER=tuple(range(2015,2019))
OUTER=tuple(range(2019,2026))
SIX=[14,27,48,17,43,11]


@dataclass
class Day:
    date:str
    exit:str
    x:np.ndarray
    valid:np.ndarray
    y:np.ndarray
    relative:np.ndarray
    gross:np.ndarray
    sim:np.ndarray
    tie:np.ndarray
    cash:int
    late:object


def observation(q):
    t=q[0]
    day,_,keys,x,g=t
    if len(x)<100 or not np.isfinite(x).all():
        return None
    r,cash=ic.outcome(t,q[1],q[10])
    good=np.isfinite(r)
    if good.sum()<100:
        return None
    rel=ic.center(g,r)
    y=sc.percentiles(rel[good,None])[:,0]*np.sqrt(3.)
    if not y.std()>0:
        return None
    z=sc.percentiles(x)
    norm=z/np.where(np.linalg.norm(z,axis=0)>0,np.linalg.norm(z,axis=0),np.inf)
    sim=np.abs(norm.T@norm)
    # Same tie rules as production: larger liquidity, then ticker, then market.
    tie=np.array([int.from_bytes(k[1],'big')*2+k[0] for k in keys],dtype=np.int64)
    late=None
    if len(q)>11 and q[11][0][:4]==day[:4] and day>='20190101':
        future,_=ic.outcome(t,q[2],q[11])
        late=ic.center(g,future)
    return Day(day,q[10][0],z,good,y,rel,r,sim,tie,cash,late)


def history(frames):
    rows=[];q=deque();totals=[0,0,0]
    for t in frames:
        if q and q[-1][0]>=t[0]:
            raise ValueError('calendar order')
        q.append(t)
        totals[0]+=1
        totals[1]+=len(t[2])
        if len(q)>11:
            d=observation(q)
            if d is not None:
                rows.append(d)
            else:
                totals[2]+=len(q[0][2])
            q.popleft()
    if len(q)!=11:
        raise ValueError('short history')
    d=observation(q)
    if d is not None:
        rows.append(d)
    else:
        totals[2]+=len(q[0][2])
    q.popleft()
    if sum(len(d.x) for d in rows)+totals[2]+sum(len(t[2]) for t in q)!=totals[1]:
        raise ValueError('history reconciliation')
    return rows,q[-1],totals+[sum(len(t[2]) for t in q)]


def split(days,year):
    cut=str(year)+'0101'
    end=str(year+1)+'0101'
    train=[d for d in days if d.exit<cut]
    val=[d for d in days if d.date>=cut and d.exit<end]
    if not train or not val or train[-1].exit>=val[0].date:
        raise ValueError('purge')
    return train,val


def gram(days,cols,family):
    """Each day gets one vote; center within day on observable training rows."""
    p=sc.basis(np.zeros((2,len(cols))),family).shape[1]
    A=np.zeros((p,p)); b=np.zeros(p)
    for d in days:
        x=sc.basis(d.x[d.valid][:,cols],family)
        x-=x.mean(0)
        A+=x.T@x/len(x)
        b+=x.T@d.y/len(x)
    return A/len(days),b/len(days)


def forward(A,b,corr):
    """Greedy gain from the ridge Schur complement; mask direct duplicates."""
    mat=A.copy()+np.eye(len(A))*.03
    r=b.copy()
    open_=np.ones(len(A),bool)
    selected=[];removed=[]
    while open_.any():
        gain=r*r/np.maximum(mat.diagonal(),1e-14)
        j=int(np.argmax(np.where(open_,gain,-np.inf)))
        selected.append(j)
        open_[j]=False
        for k in np.flatnonzero(open_ & (corr[j]>=CUT)):
            removed.append([int(k),j,round(float(corr[j,k]),6)])
            open_[k]=False
        c=mat[:,j].copy()
        r-=c*r[j]/c[j]
        mat-=np.outer(c,c)/c[j]
    return selected,removed


def select(days):
    corr=np.median(np.stack([d.sim for d in days]),axis=0)
    A,b=gram(days,list(range(50)),'linear')
    seq,removed=forward(A,b,corr)
    if np.any(np.triu(corr[np.ix_(seq,seq)],1)>=CUT) or len(seq)+len(removed)!=50:
        raise ValueError('dedup')
    return seq,removed


def terms(n,kind,k):
    loc=list(range(k))
    if kind!='linear':
        loc+=list(range(n,n+k))+list(range(2*n,2*n+k))
    if kind=='cross':
        a,b=np.triu_indices(min(8,n),1)
        loc+=list(3*n+np.flatnonzero(b<k))
    return loc


def solve(A,b,p):
    return np.linalg.solve(A+np.eye(len(A))*p,b)


def candidate_models(days,seq,configs):
    """All configurations use the same training data, never the evaluation year."""
    n=len(seq)
    A,b=gram(days,seq,'cross')
    weights=np.zeros((len(A),len(configs)))
    for j,(kind,lim,lam) in enumerate(configs):
        loc=terms(n,kind,min(n,lim))
        weights[loc,j]=solve(A[np.ix_(loc,loc)],b[loc],lam)
    return weights


def fit(days,cols,config):
    kind,lim,lam=config
    features=cols[:lim]
    A,b=gram(days,features,kind)
    return dict(version=sc.VERSION,family=kind,limit=lim,penalty=lam,features=features,
                weights=solve(A,b,lam).tolist(),columns=list(factors.NAMES),
                first=days[0].date,last_signal=days[-1].date,last_exit=days[-1].exit,
                training_days=len(days),training_rows=sum(int(d.valid.sum()) for d in days),
                target='rank of 10-session market and liquidity adjusted return',
                entry=1,horizon=10,correlation_cutoff=CUT)


def pred(model,d):
    return sc.basis(d.x[:,model['features']],model['family'])@sc.coefficients(model)


def daily_ic(scores,rel):
    ok=np.isfinite(rel)
    if ok.sum()<100:
        return np.full(scores.shape[1],np.nan)
    return ic.units(scores[ok]).T @ ic.units(rel[ok,None])[:,0]


def tune(days):
    yearly=[];all_days=[]
    for year in INNER:
        train,test=split(days,year)
        seq,_=select(train)
        w=candidate_models(train,seq,CONFIGS)
        stats=np.stack([daily_ic(sc.basis(d.x[:,seq],'cross')@w,d.relative) for d in test])
        if not np.isfinite(stats).all():
            raise ValueError('invalid inner validation')
        yearly.append(stats.mean(0))
        all_days.append(stats)
        print('ML_INNER_OK',year,len(train),len(test),flush=True)
    combined=np.concatenate(all_days).mean(0)
    best=int(np.argmax(combined))
    return best,np.column_stack([combined,*yearly]).tolist(),[len(a) for a in all_days]


def evaluate(scores,d):
    # Never refill an unknown outcome using the next-ranked name.
    ranks=ic.ranks(scores)
    med=(ranks-.5)/len(scores)
    y=d.relative
    def bucket(mask):
        avail=mask & d.valid[:,None]
        return np.where(d.valid,y,0)@avail/np.maximum(1,avail.sum(0))
    icv=daily_ic(scores,y)
    upper=bucket(med>=.9)
    lower=bucket(med<.1)
    target=np.full(len(y),np.nan)
    target[d.valid]=(ic.ranks(y[d.valid,None]).ravel()-.5)/d.valid.sum()
    positions=np.column_stack([np.lexsort((d.tie,-d.x[:,44],-s))[:10] for s in scores.T])
    known=d.valid[positions]
    raw=d.gross[positions]
    if not known.any(0).all():
        raise ValueError('no observable top selections')
    delayed=daily_ic(scores,d.late) if d.late is not None else np.full(scores.shape[1],np.nan)
    return np.column_stack([icv,upper,lower,upper-lower,np.nanmean(y[positions],axis=0),
                            np.nanmean(raw,axis=0),np.sum(target[positions]>=.8,axis=0)/known.sum(0),
                            np.sum(raw>0,axis=0)/known.sum(0),(~known).sum(0),delayed])


def summarize(arr):
    # Day x strategy x metric. The first entry is the selected model.
    means=np.nanmean(arr,axis=0)
    means[:,8]=arr[:,:,8].sum(0)
    mu,se,_,_=ic.hac(arr[:,:,0])
    against=arr[:,0:1,:]-arr[:,1:,:]
    _,paired,_,_=ic.hac(against[:,:,[0,4,5]].reshape((len(arr),-1)))
    paired=paired.reshape((-1,3))
    return dict(days=len(arr),late_days=int(np.isfinite(arr[:,0,9]).sum()),
                means=means.tolist(),ic_se=se.tolist(),paired_se=paired.tolist())


def validate(days,config,years):
    yearly={}
    totals=[]
    for yr in years:
        train,test=split(days,yr)
        seq,_=select(train)
        model=fit(train,seq,config)
        six=fit(train,SIX,config)
        full=fit(train,seq+[k for k in range(50) if k not in seq],(config[0],50,config[2]))
        rows=[]
        for d in test:
            scores=np.column_stack([pred(model,d),-d.x[:,14],d.x[:,11],pred(six,d),pred(full,d)])
            rows.append(evaluate(scores,d))
        a=np.stack(rows)
        totals.append(a)
        yearly[yr]=dict(features=model['features'],train_end=train[-1].exit,train_days=len(train),
                        start=test[0].date,last=test[-1].date,end=test[-1].exit,
                        rows=sum(len(d.x) for d in test),unknown=sum(int((~d.valid).sum()) for d in test),
                        cash=sum(d.cash for d in test),**summarize(a))
        print('ML_OUTER_OK',yr,len(train),len(test),flush=True)
    return yearly,summarize(np.concatenate(totals))


def seal_model(store,key,model,asof,x):
    model['asof']=asof
    if model['last_exit']>asof:
        raise ValueError('training cutoff')
    raw=json.dumps(model,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    label=sc.PREFIX+asof
    previous=store.read(label,key)
    if not previous:
        if len(store.assets)>=990:
            raise ValueError('archive capacity')
        store.write(label,key,{'model.json':raw})
    elif previous.get('model.json')!=raw:
        raise ValueError('different vintage already exists')
    recovered,digest=sc.read_model(store,key,asof)
    expected=sc.predict(model,x)
    actual=sc.predict(recovered,x)
    if not np.isfinite(expected).all() or not np.array_equal(expected,actual) or np.std(actual)<=0:
        raise ValueError('scoring integrity')
    return dict(digest=digest,n=len(actual),spread=float(np.std(actual)),terms=len(model['weights']))


def run(store,key):
    days,t,counts=history(ic.stream(store,key))
    asof,_,_,latest,_=t
    print('ML_PANEL_OK',asof,len(days),counts,flush=True)
    best,grid,inner_days=tune(days)
    config=CONFIGS[best]
    years,outer=validate(days,config,OUTER)
    newer,later=validate(days,config,range(2026,int(asof[:4])+1))
    seq,removed=select(days)
    model=fit(days,seq,config)
    info=seal_model(store,key,model,asof,latest)
    # Independent latest-partition read, with identical production ordering.
    restored,digest,latest_day,arr,scores,order=sc.score_archive(store,key,asof)
    if (latest_day!=asof or digest!=info['digest'] or not np.array_equal(arr['values'],latest)
            or not np.allclose(sc.predict(model,latest),scores,rtol=1e-12,atol=1e-12)
            or np.any(np.diff(scores[order])>0)):
        raise ValueError('independent inference')
    report=dict(asof=asof,counts=counts,inner_days=inner_days,grid=grid,best=best,configs=CONFIGS,
                outer=outer,years=years,later=later,newer=newer,order=seq,removed=removed,
                model={k:v for k,v in model.items() if k not in ('columns','weights')},verify=info)
    h=hashlib.sha256()
    for k,v in report.items():
        row=json.dumps([k,v],separators=(',',':'),allow_nan=False)
        h.update((row+'\n').encode())
        print('ML_AGG',row)
    print('ML_COMPLETE',h.hexdigest(),flush=True)


if __name__=='__main__':
    try:
        key=os.environ['KRX_TOKEN'].strip()
        if not key:
            raise ValueError('no secret')
        run(Draft(),key)
    except Exception as err:
        import traceback
        print('ML_FAILED',type(err).__name__,[f.lineno for f in traceback.extract_tb(err.__traceback__)])
        sys.exit(1)
