"""Reconcile a synthetic barrier with a next-open payoff. Training only."""
from collections import defaultdict
from dataclasses import dataclass
import numpy as np

from ...data import HOLD,SEG,O,C,H,L,RAW,FEE
from ...evaluate import emit
from .learn_outcomes import sources,outcomes,clipped
from .payoff_contrasts import utility

CUBE=('fixed','V','C','VC','N','VN','CN','VCN')
UNLIMITED=('U',)+tuple(k+'U'for k in CUBE[1:])
CASES=CUBE+UNLIMITED+('F','FU')
BOOKS=('B','openNet','hw')+CASES
# Width groups use the existing B bounds, not a threshold chosen on returns.
STRATA=('atr2','middle','atr6')


@dataclass
class Evaluation:
    net:np.ndarray
    stop:np.ndarray
    target:np.ndarray
    both:np.ndarray
    breach:np.ndarray


def labels(db,src,variable,close,delay,*,upfirst=False):
    x=src.y.start
    if not len(x.ix) or np.max(x.t)+HOLD>=db.days:raise ValueError('incomplete horizon')
    costs=src.classic.costs
    enter=db.tape[db.lut[x.t+1,x.sid]]
    basis=np.where(x.fill,enter[:,O],1.)
    unit=enter[:,RAW]/np.where(x.fill,x.raw*(1.+FEE),1.)
    threshold=1.-(db.stops[x.ix].astype(float) if variable else np.full(len(x.ix),.07))
    # Preserve the same source dtype and rounding as the incumbent simulator.
    if variable:threshold=(1-db.stops[x.ix]).astype(float)
    net=np.where(x.fill,np.nan,0.)
    active=x.fill.copy()
    broken=np.zeros_like(active)
    mark=np.ones(len(x.ix))
    sold=broken.copy()
    wide=broken.copy()
    touched=broken.copy()
    recovered=broken.copy()
    pending=broken.copy()
    for j in range(1,HOLD+1):
        u=x.t+j
        bar=db.tape[db.lut[u,x.sid]]
        broken|=active&(bar[:,SEG]!=x.seg)
        fees=db.tax[u]+FEE
        if j==HOLD:
            censor=active&broken
            net[censor]=(unit*mark*(1-costs.cut)*(1-fees-costs.slip))[censor]-1
            active&=~censor
        valid=active&~broken
        op,cl,hi,lo=(bar[:,O:L+1]/basis[:,None]).T
        tradable=valid&~((hi==lo)&(hi<.72*mark))
        opening=tradable&pending
        free=tradable&~pending
        up=np.maximum(op,hi/(1+costs.through))>=1.15-1.e-10
        low=lo<=threshold+1.e-10
        end=cl<=threshold+1.e-10
        wide|=free&up&low&(op<1.15-1.e-10)
        recovered|=free&low&~end&~up
        take=free&up
        if not(close or upfirst):take&=(~low|(op>=1.15-1.e-10))
        flag=free&~take&(end if close else low)
        early=flag if not delay else np.zeros_like(free)
        done=opening|take|early|(tradable&(j==HOLD))
        price=np.where(opening,op,np.where(take,np.maximum(op,1.15),
                       np.where(early,threshold,cl)))
        net[done]=(unit*price*(1-costs.slip)*(1-fees))[done]-1.
        sold|=opening|early
        touched|=take
        active&=~done
        pending|=flag&active
        mark[valid]=cl[valid]
    if not np.array_equal(active,~np.isfinite(net)):raise ValueError('maturity mismatch')
    return Evaluation(net,sold,touched,wide,recovered)


def group(x):
    return np.where(x<=.02,0,np.where(x>=.06,2,1))


def pairs(db,src):
    bag={}
    for k in (*CUBE,'F'):
        mode='VN' if k=='F'else k
        result=labels(db,src,'V'in mode,'C'in mode,'N'in mode,upfirst=k=='F')
        bag[k]=result
    actual=outcomes(db,src,False)
    np.testing.assert_allclose(actual.net,bag['VCN'].net,atol=1.e-10,rtol=0,equal_nan=True)
    return bag,actual


def summarize(sums,cohort,key,values):
    for i,tag in enumerate(STRATA):
        sel=cohort==i
        sums[key,tag]+=np.asarray([v[sel].sum() for v in values],float)


def archive(db,batch=20000):
    ids=np.flatnonzero((db.year[db.t]>=2014)&(db.t+HOLD<db.days))
    design={k:np.full(db.n,np.nan) for k in BOOKS[1:]}
    bank=defaultdict(lambda:np.zeros(13))
    held=np.zeros(4)
    for start in range(0,len(ids),batch):
        ix=ids[start:start+batch]
        s=sources(db,ix)['B']
        group_id=group(db.x[ix,32])
        forest,actual=pairs(db,s)
        valid=np.logical_and.reduce([np.isfinite(q.net)for q in forest.values()])
        valid&=np.isfinite(actual.net)
        known=np.isfinite(db.utility[ix])
        ok=valid&known
        held+=[len(ix),valid.sum(),np.isfinite(actual.net).sum(),ok.sum()]
        design['openNet'][ix]=clipped(actual.net)
        design['hw'][ix]=utility(actual.net,'HW')
        for f,k in zip((*CUBE,'F'),(*UNLIMITED,'FU'),strict=True):
            m=forest[f]
            for name,target in [(f,clipped(m.net)),(k,utility(m.net,'HW'))]:
                design[name][ix]=np.where(valid,target,np.nan)
                # Matched label comparisons have identical membership and no issuers.
                row=[ok,ok&actual.fill,m.stop&ok,m.target&ok,m.both&ok,m.breach&ok,
                    (np.sign(target)!=np.sign(db.utility[ix]))&ok,
                    (m.net<-.07)&ok,(m.net<-.12)&ok]
                row.extend(np.where(ok,q,0.) for q in (target,db.utility[ix],m.net,actual.net))
                summarize(bank,group_id,name,row)
    emit('rsBridgeUniverse',total=held[0],common=held[1],openKnown=held[2],withOld=held[3])
    for (model,segment),a in bank.items():
        n=a[0]
        if n<100:continue
        fields='n fill stop target both recovery change below7 below12 shaped old valuation cash'.split()
        emit('rsBridgeGroup',mode=model,segment=segment,
             **dict(zip(fields,list(a[:9])+list(100*a[9:]/n),strict=True)))
    return {'B':db.utility,**design}
