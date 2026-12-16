"""End-to-end exit volume stress; only aggregate diagnostics leave the job."""
from dataclasses import replace
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..statistics import period
from .learn_compare import ERAS,STAT
from .nu_error import adjusted,Family
from .nu_sells import RULES,Supply,tape,equivalent,fixed
from .nuroute import paths
from .hold_trials import tables
from .execution import plan
from .rulecheck import SIZES,book

NAMES=('B','NU')
ORDER=tuple((k,c)for k in NAMES for c in RULES)
PERIODS=('all','main')


def properties(pairs):
    n=len(pairs)
    q=dict(n=n)
    if n==0:return q
    v,r=zip(*pairs)
    delayed=np.array([t.duration for t in r])
    touch=np.array([s.first<t.qty and s.reason!='break' for t,s in pairs])
    forced=np.array([s.terminal>0 for s in r])
    q.update(deferred=touch.sum(),later=(delayed>0).sum(),terminal=forced.sum(),seat=delayed.sum(),
             over5=(delayed>5).sum(),excess=sum(t.excess>0 for t in r),
             after20=sum(t.end-t.day+1>20 for t in v),broken=sum(t.broken for t in r),
             units=sum(t.days>1 for t in r))
    if n>=10:
        q.update(first=100*np.mean([s.first/t.qty for t,s in pairs if not s.broken])if sum(not s.broken for s in r)>=10 else None,
            mean=delayed.mean(),p95=np.percentile(delayed,95),longest=delayed.max(),
            notFirst=sum(t.risk for t in r)/1.e6,unplaced=sum(t.residual for t in r)/1.e6,
            cashGap=sum(t.proceeds-s.hypothetical for t,s in pairs)/1.e6,
            avg=100*np.mean([a.pnl for a in v]))
        if touch.sum()>=10:q.update(extra=delayed[touch].mean())
    return q


def indicators(r):
    fields=r.metrics()
    z={k:fields[k]for k in [*STAT,'days','stop','target','time','tail','worst'] if k!='n'}
    z.update(properties(list(zip(r.trades,r.records,strict=True))))
    return z


def changes():
    keys=[]
    rows=[]
    def row(a,b):
        weights=np.zeros(len(ORDER))
        weights[ORDER.index(b)]=1
        weights[ORDER.index(a)]=-1
        keys.append('/'.join([*a,*b]))
        rows.append(weights)
    for k in NAMES:
        for mode in tuple(RULES)[1:]:row((k,'free'),(k,mode))
    for mode in RULES:row(('B',mode),('NU',mode))
    return tuple(keys),np.array(rows)


class Joint:
    def __init__(self,x,years,meta):
        self.values=x
        self.attrs=meta
        keys,self.w=changes()
        self.names=('paired',)+keys
        self.baseline=Family(x,meta,ORDER,years=years)

    def sample(self,*args):
        # Each contrast sums to zero, so subtracting the baseline first is exact.
        raw=self.baseline.sample(*args)
        return raw@self.w[:,1:].T


def run(db,src,span,supply,meta):
    logs=[]
    for k in NAMES:
        s=src[k][meta['entry']]
        if meta['mature']:
            s=replace(s,queue=[v if t+25<=span[1]else []for t,v in enumerate(s.queue)])
        size,m=meta['size'],meta['minute']
        cap=size*1.e6
        base=book(db,s,span,m,size=size)
        for mode,rule in RULES.items():
            z=tape(db,s,span,cap,m,rule,supply)
            if mode=='free':equivalent(base,z)
            v=indicators(z)
            assert len(z.trades)>=10
            logs.append(np.diff(np.log(z.nav[1:])))
            tags=dict(**meta,model=k,sale=mode)
            if size==100 and not meta['mature']:
                for reason in ('stop','time','target'):
                    part=[(t,q)for t,q in zip(z.trades,z.records,strict=True)if q.reason==reason]
                    emit('rsSaleReason',**tags,reason=reason,**properties(part))
            if size==100 and not meta['mature']:
                # Isolate the counterfactual exit effect on *identical*
                # purchases and then reconcile all sizing/occupancy feedback.
                delta=fixed(db,s,base,rule,supply)
                direct=100*delta.sum()/cap
                gap=100*(z.nav[-1]-base.nav[-1])/cap
                v.update(direct=direct,path=gap-direct,gap=gap,impacted=(np.abs(delta)>.01).sum())
                if mode=='free':assert abs(gap)+abs(direct)<.00001
            emit('rsSaleCash',**tags,**v)
    return Joint(np.column_stack(logs),base.length,meta)


def study(db):
    series=paths(db,prepare(db),(100,))[100]
    tables2={k:tables(plan(db,series[k],'regular')) for k in NAMES}
    supply=Supply(db)
    for p in PERIODS:
        span=period(db,ERAS[p])
        bank=[]
        for size in SIZES:
            for e in ('B','touch'):
                for minutes in (0,5):
                    tags=dict(size=size,entry=e,minute=minutes,period=p)
                    bank.append(run(db,tables2,span,supply,dict(**tags,mature=0)))
                    if size==100:run(db,tables2,span,supply,dict(**tags,mature=1))
        for z in adjusted(bank):
            del z['control']
            source,ref,target,sale=z.pop('mode').split('/')
            emit('rsSaleCI',base=source,ref=ref,model=target,sale=sale,**z)
