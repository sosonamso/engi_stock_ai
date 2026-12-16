"""As-of replicas of the holdings dashboard's historical cohort scores.
All tables and individual observations stay on the isolated research runner.
"""
from dataclasses import dataclass
import json
import numpy as np
import swing_scores
from ...data import SEG,O,C,H,L,RAW,HOLD,FEE,SLIP
from ...evaluate import emit


CUTOFF=2019
START=2022
QUANTILES=(.10,.25,.5,.75,.9,.95,.98,.99,.995,.999)


def load_check(store,key,root):
    # This call reads only a cached calibration. Never run the writer.
    cache=store.read(swing_scores.CACHE,key)
    if cache:
        payload=json.loads(cache['cohorts.json'])
        (root/'score_check.json').write_text(json.dumps({
            'edges':payload['edges'],'stats':payload['stats']},allow_nan=False))


def historical(db,t):
    """Reconstruct swing_scores.realized. Unlike the trading ledger the
    display reference omits trades broken before their exit. Keep that
    convention only for the point score, never for the strategy P&L.
    """
    if t+HOLD>=db.days:raise ValueError('truncated')
    sl=db.sl(t)
    keys=db.sid[sl]
    here=db.tape[db.lut[t,keys]]
    fut=db.tape[db.lut[t+1:t+HOLD+1,keys]]
    series=fut[:,:,SEG]==here[:,SEG]
    path=np.where(series[:,:,None],fut[:,:,O:L+1],np.nan)
    base=path[0,:,0].copy()
    alive=(base>0)&(base<=1.28*here[:,C])
    path/=base[None,:,None]
    stop=1-np.clip(2*db.x[sl,32],.04,.12)
    net=np.full(len(keys),np.nan)
    pending=np.zeros(len(keys),bool)
    for j,(op,cl,hi,lo) in enumerate(path.transpose(0,2,1)):
        alive&=np.isfinite(cl)
        blocked=(hi==lo)&(hi<.72*(path[j-1,:,1] if j else 1.))
        px=np.where(pending|(op>=1.15),op,np.where(hi>=1.15,1.15,cl))
        sell=alive&~blocked&(pending|(hi>=1.15)|(j==HOLD-1))
        net[sell]=px[sell]*(1-SLIP)*(1-FEE-db.tax[t+1+j])/((1+SLIP)*(1+FEE))-1
        alive&=~sell
        pending|=cl<=stop
    return net


def calibrate(rows,cutoff):
    """Annual expansion, grouping signs and score rounding as on the site."""
    train=[row for row in rows if row[1]<cutoff]
    if not train or not all(a<b<cutoff for a,b,*_ in train):raise ValueError('maturity')
    scores=np.concatenate([r[3] for r in train])
    edges=np.quantile(scores,QUANTILES)
    cube=np.zeros((66,5))
    for _,_,m,raw,net in train:
        bucket=np.searchsorted(edges,raw)+11*m
        present=np.isfinite(net)
        count=np.bincount(bucket[present],minlength=66)
        gain=np.bincount(bucket[present],weights=net[present],minlength=66)
        win=np.bincount(bucket[present],weights=(net[present]>0),minlength=66)
        absent=np.bincount(bucket[~present],minlength=66)
        cube+=np.column_stack((count,count>0,gain,win,absent))
    table={}
    for k,(n,days,total,wins,excluded) in enumerate(cube):
        if n>=100 and days>=40:
            table[f'{k//11}-{k%11}']=[swing_scores.points(total/n),round(total/n*100,3),
                round(100*wins/n,1),int(n),int(days),int(excluded)]
    return {'edges':edges.tolist(),'stats':table},dict(first=train[0][0],last=train[-1][1],
          sessions=len(train),n=len(scores),missing=cube[:,4].sum(),valid=len(table))


def lookup(ref):
    # -1 is missing. 0 is a valid point score.
    ar=np.full((6,11),-1,dtype=np.int16)
    neg=np.zeros_like(ar,dtype=np.int8)
    for key,q in ref['stats'].items():
        a,b=map(int,key.split('-'))
        ar[a,b]=q[0]
        neg[a,b]=q[1]<0
    return ar,neg


@dataclass
class Monitor:
    index:np.ndarray
    rank:np.ndarray
    bucket:np.ndarray
    regime:np.ndarray
    points:np.ndarray
    negative:np.ndarray

    def row(self,db,t,k):
        if t<0:return -1
        return int(self.index[db.lut[t,k]])

    def pair(self,db,t,k):
        i=self.row(db,t,k)
        prior=self.row(db,t-1,k)
        now=int(self.points[i]) if i>=0 else -1
        prev=int(self.points[prior]) if prior>=0 else -1
        if min(now,prev)<0:move=None
        else:move=now-prev
        return i,prior,now,prev,move

    def cause(self,db,t,i,p):
        if min(i,p)<0 or min(self.points[p],self.points[i])<0:return 'unknown'
        if db.year[t]!=db.year[t-1]:return 'annual'
        if self.regime[t]==self.regime[t-1]:
            return 'bucket' if self.bucket[i]!=self.bucket[p] else 'unchanged'
        return 'both' if self.bucket[i]!=self.bucket[p] else 'market'


def dashboard(db,top):
    start=int(np.searchsorted(db.year,CUTOFF))
    # Observed, complete outcome windows only. Last needed label is in 2025.
    history=[]
    state=np.zeros(db.days,dtype=np.int8)
    rank=np.full(db.n,-1,dtype=np.int32)
    bucket=np.full(db.n,-1,dtype=np.int8)
    points=np.full(db.n,-1,dtype=np.int16)
    negative=np.zeros(db.n,dtype=bool)
    index=np.full(len(db.tape),-1,dtype=np.int32)
    for t in np.flatnonzero(db.year>=db.first):
        sl=db.sl(t)
        idx=db.lut[t,db.sid[sl]]
        assert (idx>0).all() and len(np.unique(idx))==len(idx)
        index[idx]=np.arange(sl.start,sl.stop)
        state[t]=swing_scores.regime(db.x[sl])
        order=np.lexsort((-db.x[sl,44],-db.base[sl]))
        rank[sl][order]=np.arange(1,len(order)+1)
        assert db.allowed[t]==(state[t]>=3)
        if top[t]:assert (rank[top[t]]==np.arange(1,11)).all()
        if t>=start and t+HOLD<db.days and db.year[t+HOLD]<2026:
            history.append((db.dates[t],db.dates[t+HOLD],int(state[t]),db.base[sl],historical(db,t)))
    for year in range(START,2027):
        ref,summary=calibrate(history,str(year)+'0101')
        assert summary['last']<str(year)+'0101'
        check=db.root/'score_check.json'
        if year==2026 and check.is_file():
            old=json.loads(check.read_text())
            oldpoints,oldneg=lookup(old)
            p,n=lookup(ref)
            summary.update(sameStats=int(old['stats']==ref['stats']),
                sameThresholds=int(np.allclose(ref['edges'],old['edges'],atol=1.e-10,rtol=1.e-10)),
                samePoints=int(np.array_equal(p,oldpoints)),sameNegative=int(np.array_equal(n,oldneg)))
            ref=old
        score,neg=lookup(ref)
        seen=available=elig=topraw=0
        for t in np.flatnonzero(db.year==year):
            sl=db.sl(t)
            j=np.searchsorted(ref['edges'],db.base[sl])
            points[sl],negative[sl]=score[state[t],j],neg[state[t],j]
            bucket[sl]=j
            seen+=len(j)
            available+=int((points[sl]>=0).sum())
            if top[t]:
                elig+=10
                topraw+=int((points[top[t]]>=0).sum())
        emit('rsAnnualCheck',year=year,evaluated=seen,scorable=available,
             ranked=elig,topKnown=topraw,**summary)
    return Monitor(index,rank,bucket,state,points,negative)
