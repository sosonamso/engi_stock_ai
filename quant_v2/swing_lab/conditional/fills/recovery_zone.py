"""The prior 20/60 breadth state. No individual observations are printed."""
from collections import defaultdict
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ...rebuild.validation import circular_sum
from ...rebuild.book import TESTS
from ..observations import extra
from ..ledger import original,simulate,metrics
from .missing import evaluate_all,peers,clusters

CUTS=((.5,.35),(.45,.30),(.45,.35),(.45,.40),(.50,.30),(.50,.40),(.55,.30),(.55,.35),(.55,.40))


def state(db,short=.5,long=.35):
    return (db.breadth[:,0]>=short)&(db.breadth[:,1]<=long)&(np.diff(db.ptr)>=100)


def onset(mask,lag=20):
    days=np.flatnonzero(mask)
    v=np.zeros(len(mask),bool)
    if len(days):v[days[np.r_[True,np.diff(days)>lag]]]=True
    return v


def panel(db):
    dates=np.flatnonzero((np.diff(db.ptr)>=100)&(np.arange(db.days)+HOLD<db.days))
    assert len(dates)>100
    out=np.full((db.days,3,4),np.nan)
    a=extra(db)
    for t in dates:
        ok,y,ext=evaluate_all(db,t,TESTS['strict'])
        board=a[db.lut[t,db.sid[db.sl(t)]],1]
        for j,x in enumerate([np.ones(len(y),bool),board==0,board==1]):
            if x.sum()<10:continue
            out[t,j]=[100*y[x].mean(),100*np.mean(y[x]>0),x.sum(),ok[x].sum()]
    emit('rsZoneDates',first=db.dates[dates[0]],complete=len(dates),last=db.dates[dates[-1]])
    return out


def sample(x,flag,span,confidence=False):
    a,b=span
    trade=np.flatnonzero(flag&np.isfinite(x[:,0])&(np.arange(len(x))>=a)&(np.arange(len(x))+HOLD<=b))
    marks=clusters(trade)
    info=dict(days=len(trade),episodes=len(set(marks.values())),names=int(x[trade,2].sum()),
              openings=int(x[trade,3].sum()))
    if not len(trade) or info['openings']<10:return info
    y=x[trade,0]
    first=np.r_[True,np.diff(trade)>HOLD]
    h=np.cumsum(first)-1
    by=np.bincount(h,weights=y)/np.bincount(h)
    info.update(mean=y.mean(),win=x[trade,1].mean(),mid=np.median(y),positive=100*(y>0).mean(),
        allEpisodes=by.mean(),good=(by>0).sum(),minimum=by.min(),maximum=by.max(),first=y[first].mean())
    if len(by)>1:
        reduced=(y.sum()-np.bincount(h,weights=y))/(len(y)-np.bincount(h))
        info.update(exclude=[min(reduced),max(reduced)])
    if confidence and len(trade)>=10 and b-a>60:
        z=np.zeros((b-a+1,2))
        z[trade-a]=np.column_stack((np.ones(len(y)),y))
        d=circular_sum(z,60,4000,12671)
        ok=d[:,0]>0
        if ok.mean()>.95:info.update(interval=np.percentile(d[ok,1]/d[ok,0],[2.5,97.5]))
    return info


def diagnostic(db,periods):
    y=panel(db)
    zone=state(db)
    base=db.breadth[:,0]>=.50
    weak=db.breadth[:,1]<=.35
    before=np.flatnonzero(np.isfinite(y[:,0,0])&(db.year<2012))
    allitems=dict(periods)
    allitems.update(early=db.span(2012,2015),whole=db.span(2012,2026))
    if len(before):allitems.update(warm=(int(before[0]),int(before[-1])))
    for p,w in allitems.items():
        for k,flag in dict(zone=zone,onset=onset(zone),normal=base&~weak,off=~base&weak,risk=~base).items():
            for j,m in enumerate(('all','kospi','kosdaq')):
                emit('rsZoneMarket',period=p,mode=k,board=m,**sample(y[:,j],flag,w,True))
        for short,long in CUTS:
            emit('rsZoneGrid',period=p,short=short,long=long,**sample(y[:,0],state(db,short,long),w))
    return y


def screen(db,queue,terms,scale=1.,ref=None):
    reduce={i for row in queue for i in sorted(row,key=lambda j:db.x[j,32])[8:]}
    def cap(i):return scale*(.05 if i in reduce else .10)
    if ref is not None:return replace(ref,queue=queue,cap=cap)
    return original(db,queue,classic=terms,cap=cap)


def select(rows,mask):
    return [r if mask[t] else [] for t,r in enumerate(rows)]


def menus(db,top):
    zone=state(db)
    names={k:[[] for _ in range(db.days)] for k in ('second','third','liquid','delay')}
    pool={}
    for t in np.flatnonzero(zone&(db.year>=2016)):
        sl=db.sl(t)
        q=np.lexsort((-db.x[sl,44],-db.base[sl]))
        assert np.array_equal(q[:10]+sl.start,top[t])
        selected=q+sl.start
        names['second'][t]=list(selected[10:20])
        names['third'][t]=list(selected[20:30])
        names['liquid'][t]=list(np.argsort(-db.x[sl,44],kind='stable')[:10]+sl.start)
        if t+1<db.days:
            later=db.sl(t+1)
            known={db.sid[i]:i for i in range(later.start,later.stop)}
            names['delay'][t+1]=[known[db.sid[i]] for i in top[t] if db.sid[i] in known]
        parents=list(peers(db,t,q[:10],q[10:]))
        # Fallback is needed if competing peer cells contain the same names.
        pool[t]=(selected[10:],selected[:30],[x+sl.start for j,x in parents])
    return names,pool


def shuffle(db,pool,kind,rng):
    queue=[[] for t in range(db.days)]
    alternate=0
    for t,(field,top,siblings) in pool.items():
        if kind=='top':row=list(rng.choice(top,10,replace=False))
        elif kind=='blind':row=list(rng.choice(field,10,replace=False))
        elif kind=='peer':
            row=[]
            for match in siblings:
                options=match[~np.isin(match,row)] if row else match
                if not len(options):
                    alternate+=1
                    options=field[~np.isin(field,row)]
                row.append(int(rng.choice(options)))
        else:raise ValueError('placebo')
        assert len(set(row))==10
        queue[t]=row
    return queue,alternate


def random_accounts(db,trial,ref,pool,span,reps=300):
    years=trial.length
    def get(r):
        v=r.nav
        return [100*((v[-1]/v[0])**(1/years)-1),100*(v/np.maximum.accumulate(v)-1).min(),
             len(r.trades),100*np.mean([x.pnl>0 for x in r.trades]),
             100*np.mean([x.pnl for x in r.trades]),100*np.mean(r.exposure)]
    yard=np.array(get(trial))
    rng=np.random.default_rng(817842)
    for k in ('blind','peer','top'):
        samples=[]
        missed=0
        for j in range(reps):
            orders,extra_count=shuffle(db,pool,k,rng)
            pool0=screen(db,orders,ref.classic,ref=ref)
            r=simulate(db,[pool0],span)
            samples.append(get(r))
            missed+=extra_count
        mat=np.asarray(samples)
        emit('rsZoneRandom',mode=k,reps=reps,reroutes=missed,real=yard,
             reference=np.percentile(mat,[2.5,50,97.5],axis=0),
             higher=100*(mat>=yard-1.e-8).mean(0),
             both=100*np.mean((mat[:,0]>=yard[0])&(mat[:,1]>=yard[1])))
