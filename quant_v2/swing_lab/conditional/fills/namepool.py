"""Retrospective random near-neighbor and priority controls, replayed with cash."""
from dataclasses import replace
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..observations import extra
from ..statistics import period
from ..ledger import simulate
from .execution import plan,recovery_arms
from .hold_trials import tables
from .name_match import day
from .marketedge import ERAS
from .fast import ticket,play,years
from .contest import bands

DRAWS=300
REPS=4000
WIDTH=12
EPOCH=('all','main','recent','y26')


def slates(db,top,days):
    board=extra(db)[db.lut[db.t,db.sid],1]
    empty=np.full(len(board),-1)
    seq={k:[] for k in ('risk','path')}
    backup=0
    for t in days:
        d=day(db,t,top[t],board,empty,False)
        z=d.outside
        other=d.exchange[d.chosen,None]!=d.exchange[z][None,:]
        backup+=((~other).sum(1)<WIDTH).sum()
        for k in seq:
            rows=np.broadcast_to(z,other.shape)
            order=np.lexsort((rows,d.score[k][:,z],other),axis=1)
            seq[k].append(z[order[:,:WIDTH]]+d.a)
    emit('rsPoolSource',offers=10*len(days),width=WIDTH,insufficient=backup)
    return {k:np.array(v) for k,v in seq.items()}


def sample(pool,rng):
    n,m,h=pool.shape
    if h<m:raise ValueError('insufficient pool')
    prev=np.zeros((n,m),int)
    for j in range(m):
        choices=pool[:,j,:]
        if j:
            used=np.zeros((n,h),bool)
            for a in range(j):used|=choices==prev[:,a,None]
            count=h-used.sum(1)
            pos=rng.integers(count)
            p=np.argmax(np.cumsum(~used,axis=1)>pos[:,None],axis=1)
            assert np.all(count>0)
        else:p=rng.integers(h,size=n)
        prev[:,j]=choices[np.arange(n),p]
    if (np.diff(np.sort(prev,axis=1),axis=1)==0).any():raise ValueError('duplicate')
    return prev


def as_rows(db,days,order):
    out=[[] for _ in range(db.days)]
    for t,row in zip(days,order,strict=True):out[t]=row.tolist()
    return out


def source(db,days,ranks):
    y=tables(plan(db,as_rows(db,days,ranks),'regular'))['B']
    return y


def metric(r,h):
    return [100*np.expm1(np.log(r['nav'][-1]/r['nav'][0])/h),
      r['dd'],r['win'],r['n'],r['exposure'],r['offered'],r['r']]


def instructions(db,days,grid,last):
    """Build one-share marks. Caps are reassigned in each set at selection."""
    rows=[[] for _ in range(db.days)]
    for t,row in zip(days,grid,strict=True):
        rows[t]=np.unique(row).tolist()
    s=tables(plan(db,rows,'regular'))['B']
    u={}
    for t in days:
        for j in s.queue[t]:
            q=ticket(db,s,j,last)
            u[s.ids[j]]=(replace(q,cap=.10),replace(q,cap=.05))
    return u


def construct(db,days,order,lookup,last,caps=None):
    bound=np.argsort(db.x[order,32],kind='stable')
    small=np.zeros_like(order,dtype=int)
    np.put_along_axis(small,bound[:,8:],1,axis=1)
    if caps is not None:small=caps[order]
    result=[(False,0,())]*last
    for t,row,low in zip(days,order.tolist(),small.tolist(),strict=True):
        result[t]=(True,10,tuple(lookup[i][cap] for i,cap in zip(row,low)))
    return result


def optional(db,r,first,last):
    return {t:(False,r.daily,tuple(ticket(db,r,j,last) for j in r.queue[t]))
                for t in range(first,last) if r.queue[t]}


def reference(x,data):
    title='cagr dd win n exposure offered r'.split()
    x=np.asarray(x)
    hit=(data>=x-1.e-7).sum(0)
    quant=np.percentile(data,[2.5,50,97.5],axis=0)
    return dict(values={k:dict(actual=v,tiedOrHigher=h,band=b)
                for k,v,h,b in zip(title,x,hit,quant.T)},draws=len(data),
                both=((data[:,0]>=x[0])&(data[:,1]>=x[1])).sum())


def check(db,actual,arm,span,r):
    ref=simulate(db,[actual,arm],span)
    z=ref.metrics()
    error=np.max(np.abs(ref.nav-r['nav']))
    assert error<.02 and z['n']==r['n']
    assert ref.checks['submitted'].get('B',0)==r['offered']
    assert abs(z['exposure']-r['exposure'])<1.e-5 and abs(z['win']-r['win'])<1.e-5
    return error


def randomize(db,top,arm):
    spans={p:period(db,ERAS[p]) for p in EPOCH}
    first,last=spans['all']
    assert all(b==last for a,b in spans.values())
    days=np.array([t for t in range(first,last) if len(top[t])])
    real=np.array([top[t] for t in days])
    alt=slates(db,top,days)
    caps=np.zeros(db.n,np.int8)
    risk=np.argsort(db.x[real,32],kind='stable')[:,8:]
    caps[np.take_along_axis(real,risk,axis=1)]=1
    no=replace(arm,queue=[[] for row in arm.queue])
    add=optional(db,arm,first,last)
    assert not set(add)&set(days)
    baseline={}
    for step,(key,pool) in enumerate([('B',real),*alt.items(),('rank',real)]):
        look=instructions(db,days,pool,last)
        tests=[]
        counts={}
        rng=np.random.default_rng(49470+step)
        trials=1 if key=='B' else DRAWS
        for i in range(trials):
            order=real if key=='B' else rng.permuted(real,axis=1) if key=='rank' else sample(pool,rng)
            book=construct(db,days,order,look,last,caps if key=='rank' else None)
            first_check=i in (0,trials-1)
            if first_check:
                signals=source(db,days,order)
                if key=='rank':signals=replace(signals,cap=np.where(caps[signals.ids],.05,.10))
            for sleeve,src in (('solo',no),('combo',arm)):
                if sleeve=='combo':
                    for t,u in add.items():book[t]=u
                for p,span in spans.items():
                    r=play(book,span[0])
                    if first_check:tests.append(check(db,signals,src,span,r))
                    row=metric(r,years(db,span))
                    k=(sleeve,p)
                    if key=='B':baseline[k]=row
                    else:counts.setdefault(k,[]).append(row)
        emit('rsPoolAudit',mode=key,n=len(tests),error=max(tests),size=len(look))
        for (sleeve,p),rows in counts.items():
            emit('rsPoolResult',route=sleeve,mode=key,period=p,**reference(baseline[sleeve,p],np.array(rows)))


def fixed(db,top,arm):
    """Only reorder the same ten. Resolve ties by standing B rank."""
    days=np.array([t for t,row in enumerate(top) if len(row)])
    raw=np.array([top[t] for t in days])
    seq={'B':raw,'reverse':raw[:,::-1]}
    for k,j,direction in [('atr',32,1),('value',44,-1),('rs20',11,-1)]:
        order=np.argsort(direction*db.x[raw,j],kind='stable')
        seq[k]=np.take_along_axis(raw,order,axis=1)
    data={}
    base=None
    for name,ranks in seq.items():
        s=source(db,days,ranks)
        if base is None:base=s
        elif name!='B':
            # Align the half-size labels by issuer, including when ATR ties.
            cap=dict(zip(base.ids,base.cap))
            s=replace(s,cap=np.array([cap[i] for i in s.ids]))
        for p in ('all','hist','pre','main','recent','y26'):
            span=period(db,ERAS[p])
            for name2,policy in (('solo',[s]),('combo',[s,arm])):
                r=simulate(db,policy,span)
                m=r.metrics()
                data.setdefault((p,name2),{})[name]=r
                emit('rsPoolBook',mode=name,period=p,route=name2,
                     **{i:m[i] for i in 'cagr dd exposure win avg n sharpe'.split()})
    for (p,label),records in data.items():
        names=list(records)
        x=np.column_stack([np.diff(np.log(r.nav)) for r in records.values()])
        for metric,v in bands(x,names,[(k,'B')for k in names[1:]],records['B'].length,60,REPS):
            emit('rsPoolCI',metric=metric,route=label,period=p,**v)


def study(db):
    top=prepare(db)
    arm=replace(recovery_arms(db)['regular'],daily=2)
    fixed(db,top,arm)
    randomize(db,top,arm)
