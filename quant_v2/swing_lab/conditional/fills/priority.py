"""Two existing fits, list composition, queue order and matched controls."""
from dataclasses import replace
import numpy as np

from ...data import HOLD
from ...evaluate import emit
from .learn_fits import accumulate,cutoff,coefficients
from .learn_outcomes import sources
from .bridge_labels import pairs
from .payoff_contrasts import utility
from .execution import plan
from .hold_trials import tables
from .contest import paths

ORDER=('B','priority','list','NU','pair')
REORDER={'priority':'B','list':'NU'}
TERMS=('priority','list','NU','pair','orderEffect','listEffect')
WEIGHT=np.array([[-1,1,0,0,0],[-1,0,1,0,0],[-1,0,0,1,0],[-1,0,0,0,1],
                 [-.5,.5,-.5,.5,0],[-.5,-.5,.5,.5,0.]])


def targets(db,first=2011,batch=20000):
    """Only the NU column is needed but recreate every eligibility mask."""
    y=np.full(db.n,np.nan)
    ix=np.flatnonzero((db.year[db.t]>=first)&(db.t+HOLD<db.days))
    for j in range(0,len(ix),batch):
        z=ix[j:j+batch]
        forest,actual=pairs(db,sources(db,z)['B'])
        ok=np.isfinite(actual.net)&np.logical_and.reduce([np.isfinite(x.net)for x in forest.values()])
        y[z]=np.where(ok,utility(forest['N'].net,'HW'),np.nan)
    return dict(BRaw=db.utility,NURaw=y)


def compare(a,b,volume,start=0):
    """Lower rank is better. Break ties by turnover then by original order."""
    if min(len(a),len(b))<10 or not len(a)==len(b)==len(volume):raise ValueError('offers')
    if not np.isfinite([a,b,volume]).all():raise ValueError('values')
    x,y=[np.lexsort((-volume,-v)) for v in (a,b)]
    rank0,rank1=x.argsort(),y.argsort()
    q=x[:10]
    r=y[:10]
    avg=np.lexsort((-volume,rank0+rank1))[:10]
    rows=[q,q[rank1[q].argsort()],r[rank0[r].argsort()],r,avg]
    return {k:(v+start).tolist()for k,v in zip(ORDER,rows,strict=True)}


def fit(db,log,origin,first,top):
    seq={k:[[]for _ in range(db.days)]for k in ORDER}
    for year in range(first,int(db.year[-1])+1):
        begin=int(np.searchsorted(db.year,year))
        w=[]
        for k in ('B','NU'):
            mats,a=cutoff(log[k+'Raw'],year,origin=origin)
            last=a.pop('end')
            assert last<begin and db.year[last]<year
            v=coefficients(np.arange(250),mats)
            if origin==2014 and k=='B':np.testing.assert_allclose(v,db.coefficients[year,'B'],atol=1.e-7,rtol=0)
            emit('rsRuleFit',origin=origin,year=year,mode=k,cutoff=db.dates[last],first=db.dates[begin],**a)
            w.append(v)
        weights=np.column_stack(w)
        missing=0
        for t in np.flatnonzero(db.allowed&(db.year==year)):
            sl=db.sl(t)
            if sl.stop-sl.start<10:
                if year>=2014:raise ValueError('missing date')
                missing+=1
                continue
            a,b=(db.design(t)@weights).T
            rows=compare(a,b,db.x[sl,44],sl.start)
            if origin==2014 and list(top[t])!=rows['B']:raise ValueError('reference order changed')
            for k,v in rows.items():seq[k][t]=v
        if missing:emit('rsRuleShort',origin=origin,year=year,short=missing)
    return seq


def prepare_log(db):
    return accumulate(db,targets(db),np.zeros(db.days),origin=2011)


def resort(src,ranking):
    q=[]
    for row,desired in zip(src.queue,ranking,strict=True):
        if not row:
            q.append([])
            continue
        order={v:j for j,v in enumerate(desired)}
        if len(order)!=10 or len(row)>10:raise ValueError('shortlist')
        q.append(sorted(row,key=lambda v:order[src.ids[v]]))
    # Do not recalculate order-dependent ties inside the ATR weight mask.
    return replace(src,queue=q)


def setup(db,seq):
    org={k:tables(plan(db,seq[k],'regular'))for k in ORDER if k not in REORDER}
    for k,ref in REORDER.items():
        org[k]={e:resort(s,seq[k])for e,s in org[ref].items()}
    return {k:org[k]for k in ORDER}


def intervals(rows,reps=4000,block=60):
    if tuple(rows)!=ORDER:raise ValueError('accounts')
    x=np.column_stack([np.diff(np.log(v.nav[1:]))for v in rows.values()])
    years=rows['B'].length
    n=len(x)
    if n<block or block<1 or years<=0 or reps<2:raise ValueError('parameters')
    if not np.isfinite(x).all():raise ValueError('cash')
    rng=np.random.default_rng(20261216+block+n)
    starts=rng.integers(0,n,(reps,(n+block-1)//block))
    chunks=[[],[]]
    for lo in range(0,reps,32):
        j=(starts[lo:lo+32,:,None]+np.arange(block)).reshape(len(starts[lo:lo+32]),-1)[:,:n]%n
        for bank,v in zip(chunks,paths(x[j],years)):bank.append(v@WEIGHT.T)
    for name,ref,part in zip(('cagr','draw'),paths(x[None,:,:],years),chunks):
        observed=WEIGHT@ref[0]
        assert abs(observed[2]-sum(observed[-2:]))<1.e-8
        draws=np.concatenate(part)
        sigma=draws.std(0,ddof=1)
        dev=(np.abs(draws-observed)/np.where(sigma>1.e-9,sigma,np.inf)).max(axis=1)
        radius=sigma*np.quantile(dev,.95)
        for i,term in enumerate(TERMS):
            q=observed[i]
            yield dict(metric=name,term=term,block=block,reps=reps,pairs=len(TERMS),diff=q,
                interval=np.percentile(draws[:,i],[2.5,97.5]),
                simultaneous=[q-radius[i],q+radius[i]])
