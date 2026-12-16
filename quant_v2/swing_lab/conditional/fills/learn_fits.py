"""Fit the unchanged annual ridge architecture with alternative training data."""
from collections import defaultdict
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ..ledger import simulate
from ..statistics import period
from .execution import plan
from .hold_trials import tables
from .learn_outcomes import clipped


def base_clock(db,top):
    orders=[]
    cash=simulate(db,[tables(plan(db,top,'regular'))['B']],period(db,'all'),journal=orders)
    counts=np.bincount([db.t[i] for _,i,*_ in orders],minlength=db.days)
    # The day here is the decision day, never a future execution or exit.
    assert np.all(counts[~db.allowed]==0) and counts.sum()==cash.offered and counts.max()<=10
    assert (counts[db.year<2016]==0).all()
    return counts


def coefficients(n,inputs):
    a,b=inputs
    if not len(n):raise ValueError('empty design')
    g=a[np.ix_(n,n)]
    reg=.03*np.trace(g)/len(g)
    if not np.isfinite(reg) or reg<=0.:raise ValueError('ridge')
    out=np.zeros(len(b))
    out[n]=np.linalg.solve(g+reg*np.eye(len(g)),b[n])
    return out


def features():
    idx=np.arange(250)
    f=idx%50
    sector=f//10
    layer=idx//50
    z={'B':idx}
    for i,k in enumerate(('returns','relative','trend','risk','volume')):
        z[k]=idx[sector!=i]
    z.update(additive=idx[layer<3],linear=idx[layer==0],slopes=idx[(layer==0)|(layer>=3)],
             prices=idx[sector<3])
    return z


def accumulate(db,targets,counts,*,origin=2014):
    """Sufficient statistics are assigned to the year the entire label matures."""
    log=defaultdict(dict)
    names=list(targets)
    for t in range(db.days-HOLD):
        if db.year[t]<origin:continue
        sl=db.sl(t)
        if sl.stop-sl.start<100:continue
        design=db.design(t)
        term=(int(db.year[t]),int(db.year[t+HOLD]))
        weights={'all':1.}
        if db.allowed[t]:
            weights['Gate']=1.
            weights['Seat']=1.+counts[t]
        # Share the Gram calculation if the same mask applies.
        cache={}
        for tag in names:
            y=targets[tag][sl]
            ok=np.isfinite(y)
            if ok.sum()<100:continue
            key=ok.tobytes()
            if key not in cache:
                u=design[ok]
                u-=u.mean(axis=0)
                cache[key]=(u,u.T@u/len(u))
            u,g=cache[key]
            b=u.T@(y[ok]-y[ok].mean())/len(u)
            for suffix,w in weights.items():
                if tag.endswith('Raw') and suffix!='all':continue
                name=tag if suffix=='all' else tag+suffix
                if term not in log[name]:
                    log[name][term]=[np.zeros_like(g),np.zeros_like(b),0,0,0.,-1]
                v=log[name][term]
                v[0]+=w*g
                v[1]+=w*b
                v[2]+=1
                v[3]+=len(u)
                v[4]+=w
                v[5]=t+HOLD
    return log


def cutoff(hist,year,*,origin=2014):
    terms=[v for (s,m),v in hist.items() if origin<=s and m<year]
    if not terms:raise ValueError('no matured data')
    g,b,n,m,w,end=zip(*terms)
    return (sum(g),sum(b)),dict(days=sum(n),rows=sum(m),mass=sum(w),end=max(end))


def select(db,t,w):
    row=db.sl(t)
    x=db.design(t)
    val=x@w
    assert val.ndim==2 and np.isfinite(val).all()
    return [list(row.start+np.lexsort((-db.x[row,44],-col))[:10])for col in val.T]


def learned(db,top,box=None):
    if box is None:
        labels={'B':db.utility}
        sets=features()
        log=accumulate(db,labels,np.zeros(db.days))
        desc={k:(log['B'],z)for k,z in sets.items()}
    else:
        labels=dict(B=db.utility,openNet=clipped(box['B'].net),breakNet=clipped(box['touch'].net),
                    openRaw=box['B'].net,breakRaw=box['touch'].net)
        log=accumulate(db,labels,base_clock(db,top))
        desc={k:(v,np.arange(250))for k,v in log.items()}
    seq={k:[[]for _ in top] for k in desc}
    assert next(iter(seq))=='B'
    for year in range(2016,int(db.year[-1])+1):
        coefs=[]
        begin=int(np.searchsorted(db.year,year))
        for k,(history,cols) in desc.items():
            matrices,details=cutoff(history,year)
            end=details.pop('end')
            assert end<begin and db.year[end]<year
            w=coefficients(cols,matrices)
            if k=='B':
                assert np.max(np.abs(w-db.coefficients[year,'B']))<1.e-7
            coefs.append(w)
            emit('rsObjectiveFit',mode=k,year=year,features=len(cols),cutoff=db.dates[end],first=db.dates[begin],**details)
        w=np.column_stack(coefs)
        for t in np.flatnonzero((db.year==year)&db.allowed):
            order=select(db,t,w)
            if list(top[t])!=order[0]:raise ValueError('B ranking changed')
            for k,row in zip(seq,order,strict=True):
                assert len(row)==len(set(row))==10
                seq[k][t]=row
    return seq
