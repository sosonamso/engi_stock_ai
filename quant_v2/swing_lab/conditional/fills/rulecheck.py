"""Capacity, earlier history and cash starts for a post-selection comparison."""
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...shortlist import prepare
from ...evaluate import emit
from ..statistics import period
from ..ledger import simulate
from .priority import ORDER,fit,prepare_log,setup,intervals
from .learn_compare import review,STAT,RANGES,ERAS
from .nametest import spread
from .execution import recovery_arms
from .deployment import capacity
from .exitstarts import slices,WIDTHS
from .exit_path import match

REPS=4000
PRIMARY=('all','main','recent')
VINTAGE={'vintage':('20130101','20151231'),'history':'all'}
SIZES=(10,30,100,300)
CROSS=('B','NU')


def equal(db,seq,orders,spans):
    # Equal-size opportunity controls before capacity and seat competition.
    for e in ('B','touch'):
        bank={k:review(db,seq['B'],orders[k][e],e,db.days-1)for k in ('B','NU','pair')}
        for p,(a,b) in spans.items():
            d=[v[a:b-HOLD+1]for v in bank.values()]
            common=np.array([v[:,4]==10 for v in d]).all(0)
            mat=np.column_stack([common*v[:,7]/10 for v in d])
            if not common.sum()>=10:raise ValueError('few cohorts')
            for k,v,y in zip(bank,d,mat.T,strict=True):
                days,overlap,first,fill,known,filled,win,val,broken=v.sum(0)
                emit('rsRuleOffer',mode=k,period=p,entry=e,n=days*10,days=days,overlap=10*overlap/days,
                    first=100*first/days,fill=fill,known=known,matched=common.sum(),equal=y.sum()/common.sum(),
                    win=100*win/filled,avg=val/filled,ev=val/known,broken=broken)
            if len(common)>=60:
                for k,v in zip(('NU','pair'),spread(mat,common.astype(float),60,REPS),strict=True):
                    emit('rsRuleMean',period=p,entry=e,mode=k,diff=-v['estimate'],block=60,pairs=v['pairs'],
                        reps=v['reps'],interval=-np.asarray(v['raw'])[::-1],
                        simultaneous=-np.asarray(v['simultaneous'])[::-1])


def bracket(volume):
    # 10% of the initial 100m: capacity at the daily and 5-minute caps.
    if volume<1.e7/capacity(0):return 'small'
    if volume<1.e7/capacity(5):return 'mid'
    return 'large'


def attribution(db,records):
    b,r=[records[k]for k in CROSS]
    if b.nav[0]!=r.nav[0] or b.nav[0]!=1.e8:raise ValueError('reference capital')
    def parts(book,key):
        return [z for z in book.trades if key=='all' or bracket(np.expm1(float(db.x[z.ix,44])))==key]
    total=0.
    for key in ('small','mid','large','all'):
        x,y=parts(b,key),parts(r,key)
        m,values,flags=match(x,y,1.e-6)
        if key!='all':total+=values.sum()
        else:assert abs(total-values.sum())<1.e-6 and abs(total-(r.nav[-1]-b.nav[-1])*1.e-6)<1.e-6
        if min(len(x),len(y))>=10:
            m.update(cost0=sum(z.cost for z in x)/1.e6,cost1=sum(z.cost for z in y)/1.e6,
                avg0=100*np.mean([z.pnl for z in x]),avg1=100*np.mean([z.pnl for z in y]))
        yield dict(bucket=key,**m)


def book(db,src,span,m,addon=None,size=100):
    q=simulate(db,[src]+([addon]if addon is not None else []),span,
               participation=capacity(m),capital=size*1.e6)
    assert not q.checks['unresolved'] and q.checks['minCash']>-.01
    return q


def accounts(db,orders,spans,arm,sizes=SIZES):
    for p,span in spans.items():
        for e in ('B','touch'):
            for m in (0,5):
                for joint in (False,True):
                    if p in VINTAGE and joint:continue
                    for size in sizes if p not in VINTAGE else (100,):
                        focus=size==100 and not joint
                        records={}
                        meta=dict(period=p,entry=e,minute=m,overlay=int(joint),size=size)
                        for k in (ORDER if focus else CROSS):
                            r=book(db,orders[k][e],span,m,arm if joint else None,size)
                            info=r.metrics()
                            if info['n']<10:raise ValueError('small sample')
                            emit('rsRuleCash',mode=k,**meta,r2=sum(not db.allowed[db.t[z.ix]] for z in r.trades),
                                **{f:info[f]for f in STAT})
                            records[k]=r
                        if not focus:continue
                        if p in PRIMARY or p=='vintage':
                            for v in intervals(records,REPS):emit('rsRuleCI',**meta,**v)
                        for v in attribution(db,records):emit('rsRuleMove',**meta,**v)


def starts(db,orders,span,minute,kind,w):
    values=[]
    for a,b in slices(db,span,w,kind):
        pair=[]
        for k in CROSS:
            r=book(db,orders[k]['B'],(a,b),minute)
            z=r.metrics()
            assert z['n']>=10
            pair.append([z['cagr'],z['dd']])
        if kind=='year':
            emit('rsRuleYear',minute=minute,year=int(db.dates[a][:4]),days=b-a,
                old=pair[0],new=pair[1],change=np.subtract(pair[1],pair[0]))
        values.append(pair)
    x=np.asarray(values)
    if not len(x):raise ValueError('no windows')
    def qt(v):return np.percentile(v,[10,25,50,75,90])
    base=x[:,0,:]
    alt=x[:,1,:]
    delta=alt-base
    g=delta[:,0]>1.e-7
    safe=delta[:,1]>1.e-7
    emit('rsRuleWindow',minute=minute,model=kind,width=w,n=len(x),up=g.sum(),safe=safe.sum(),both=(g&safe).sum(),
        growth=qt(delta[:,0]),draw=qt(delta[:,1]),mean=delta[:,0].mean(),meanDraw=delta[:,1].mean(),
        old=qt(base[:,0]),new=qt(alt[:,0]),bad0=(base[:,0]<=0).sum(),bad1=(alt[:,0]<=0).sum())


def study(db):
    top=prepare(db)
    log=prepare_log(db)
    addon=replace(recovery_arms(db)['regular'],daily=2)
    for origin,first in ((2014,2016),(2011,2013)):
        seq=fit(db,log,origin,first,top)
        orders=setup(db,seq)
        entries=VINTAGE if origin==2011 else {p:ERAS[p]for p in RANGES}
        spans={k:period(db,p)for k,p in entries.items()}
        equal(db,seq,orders,spans)
        accounts(db,orders,spans,addon)
        if origin==2014:
            for m in (0,5):
                starts(db,orders,spans['all'],m,'year',0)
                for w in WIDTHS:
                    for k in ('monthly','separate'):starts(db,orders,spans['all'],m,k,w)
