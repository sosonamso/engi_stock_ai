"""Additional evidence. Illustrations after the first run, not new holdouts."""
import numpy as np
from dataclasses import replace

from ..data import O,C,SEG,H
from ..evaluate import emit
from ..rebuild.validation import circular_sum
from .metrics import describe,blocks,auc
from .outcomes import play,STOP
from .walk import walk,PRIMARY
from .report import masks, STRESS, match


def episodes(t, hit, net, distance=20):
    """Decluster signal dates. Report sensitivity to the best one and two bursts."""
    if not len(t):
        return dict(clusters=0)
    if (np.diff(t)<0).any():
        raise ValueError('require ordered signal times')
    days,which,count = np.unique(t,return_inverse=True,return_counts=True)
    block = np.cumsum(np.r_[False,np.diff(t)>distance])
    hits = np.bincount(block,weights=hit)
    money = np.bincount(block,weights=net)
    count_by = np.bincount(block)
    daily = np.bincount(which,weights=hit)
    profit = np.bincount(which,weights=net)
    def remove(values,keep):
        take = np.argsort(-values)[keep:]
        if not len(take):
            return []
        use = np.isin(block,take)
        return [len(t[use]),hit[use].mean()*100,net[use].mean()*100]
    return dict(clusters=len(hits),largest=count_by.max(),maxHits=hits.max(),bestCount=count_by[money.argmax()],
                dates=len(days),oneDate=count.max(),maxDaily=daily.max(),
                dayHit=100*(daily/count).mean(),dayEV=100*(profit/count).mean(),
                bestWithout=remove(money,1),twoWithout=remove(money,2),
                topDayShare=100*profit.max()/max(1.e-8,np.maximum(profit,0).sum()),
                dayMinusTop=100*(hit[which!=profit.argmax()].mean()) if len(days)>1 else None)


def panic(db,r,tag):
    e,out = r.e,r.out
    q = masks(db,r)['q90']
    shock = db.breadth[e.t,0]<.2
    for period,window in [('dev',(2019,2023)),('test',(2024,2026)),('whole',(2019,2026))]:
        a,b = db.span(*window)
        window = (e.t>=a)&(e.t<=b)
        for label,where in [('all',shock),('q90',q&shock),('others',q&~shock),
                            ('mild',q&(db.breadth[e.t,0]<.25)),('deep',q&(db.breadth[e.t,0]<.15))]:
            use = window & where
            ii = use & out.fill
            val = episodes(e.t[ii],out.hit[ii],out.net[ii])
            ci = blocks(e,out,use,(a,b),20,10000)
            emit('pbPanic',group=tag,period=period,mode=label,**val,**describe(out,use),**ci)
        emit('pbPanicMatch',group=tag,period=period,**match(r,q,window&shock,(a,b),20))


def prior_quantile(t,p,year,db,n=.9):
    """Score cutoffs use only past forecasts. Label maturity is unnecessary for
    ranks but included to match the main study exactly."""
    q = np.zeros(len(t),bool)
    for y in range(2019,2027):
        start,_ = db.span(y,y)
        tr = (t+10<start)&np.isfinite(p)
        te = (year==y)&np.isfinite(p)
        if tr.sum()>=50:
            q[te] = p[te]>=np.quantile(p[tr],n)
    return q


def projection(y,p):
    """First-order influence on the positive-vs-negative concordance."""
    y = np.asarray(y,bool)
    tau = auc(y,p)
    def percent(src,dst):
        order = np.sort(src)
        return (np.searchsorted(order,dst,side='left')+np.searchsorted(order,dst,side='right'))/(2*len(src))
    influence = np.zeros(len(p))
    influence[y] = (percent(p[~y],p[y])-tau)/y.mean()
    influence[~y] = (1-percent(p[y],p[~y])-tau)/(~y).mean()
    return tau,influence


def comparison(t,y,ref,score,span):
    a,b = span
    main,left = projection(y,ref)
    alt,right = projection(y,score)
    z = np.zeros((b-a+1,3))
    np.add.at(z,t-a,np.column_stack([np.ones(len(t)),right,left]))
    boot = circular_sum(z,20,6000,119071+a)
    v = boot[:,1:]/np.maximum(1.,boot[:,:1])
    return dict(auc=alt,aucCI=np.percentile(v[:,0]+alt,[2.5,97.5]),
                diff=alt-main,deltaCI=np.percentile(v[:,0]-v[:,1]+alt-main,[2.5,97.5]))


def recovery(db,r,tag):
    e = r.e
    o = play(db,e,STRESS['peak'])
    current = db.tape[db.lut[e.t,e.sid],C]
    opening = db.tape[db.lut[np.minimum(e.t+1,db.days-1),e.sid],O]
    # Cap a second order to require at least 3% left to the old closing high.
    cap3 = o.fill & (opening<=e.peak/1.03)
    before = current/e.peak
    p = r.prob['joint'][:,3]
    near = prior_quantile(e.t,np.where(np.isfinite(p),before,np.nan),db.year[e.t],db)
    for period,span in [('dev',(2019,2023)),('test',(2024,2026))]:
        a,b = db.span(*span)
        window = (e.t>=a)&(e.t<=b)
        ii = window&o.fill
        emit('pbDistance',group=tag,period=period,
             **comparison(e.t[ii],o.hit[ii],before[ii],p[ii],(a,b)),base=auc(o.hit[ii],before[ii]))
        for label,mask in [('all',window),('p55',p>=.55),('p65',p>=.65),('near',near),
                           ('p55clean',(p>=.55)&(before<=1./1.03))]:
            use = mask&window
            for case,out in [('peak',o),('margin',replace(o,fill=cap3)),('full',r.out)]:
                good = use & out.fill
                profitable_gap = good&(opening>=e.peak)
                emit('pbPeak',group=tag,period=period,mode=label,case=case,
                     past=profitable_gap.sum(),pred=100*p[good].mean() if good.any() else None,
                     **describe(out,use),**blocks(e,out,use,(a,b),20))


def pairs(db,r,tag):
    e,out = r.e,r.out
    yr = db.year[e.t]
    for kind in r.prob:
        score = r.prob[kind][:,0]
        g = prior_quantile(e.t,r.raw[kind][:,0],yr,db)
        for period,span in [('dev',(2019,2023)),('test',(2024,2026))]:
            a,b = db.span(*span)
            window = (e.t>=a)&(e.t<=b)
            ii = window&out.fill
            y = out.hit[ii]
            measure = comparison(e.t[ii],y,r.prob['linear'][ii,0],score[ii],(a,b))
            if kind != 'mean':
                emit('pbQCompare',group=tag,period=period,mode=kind,**measure,
                     **describe(out,g&window),**blocks(e,out,g&window,(a,b),20))


def risks(db,r):
    out,e = r.out,r.e
    p = masks(db,r)['q90']
    short = play(db,e,STRESS['stop3'])
    for period,years in [('test',(2024,2026)),('dev',(2019,2023))]:
        a,b = db.span(*years)
        use = (e.t>=a)&(e.t<=b)&p&out.fill
        tail = np.flatnonzero(use)[out.net[use].argmin()]
        new = short.net[use]-out.net[use]
        cut = use&(short.reason==STOP)&out.hit
        active = use&(out.reason==STOP)
        blocked = out.lock[tail]
        later = np.zeros(len(e),bool)
        k = e.sid
        first = db.tape[db.lut[np.minimum(e.t+1,db.days-1),k],O]
        for j in range(1,11):
            t = np.minimum(e.t+j,db.days-1)
            q = db.tape[db.lut[t,k]]
            high = first*out.target
            later |= (active & (t>out.end) & (q[:,SEG]==db.tape[db.lut[e.t,k],SEG]) &
                      ((q[:,H]>=high*1.001-1.e-8)|(q[:,O]>=high-1.e-8)))
        x = out.net[use]
        delta = np.zeros((b+1-a,2))
        np.add.at(delta,e.t[use]-a,np.column_stack([np.ones(len(x)),new]))
        draw = circular_sum(delta,20,5000,78910+a)
        emit('pbWhip',period=period,n=use.sum(),locked=int(blocked),gap=int(out.gap[tail]),
             stops=active.sum(),recovered=later.sum(),lostTargets=cut.sum(),
             helped=(new>1.e-7).sum(),hurt=(new< -1.e-7).sum(),diff=100*new.mean(),
             diffCI=np.percentile(100*draw[:,1]/np.maximum(draw[:,0],1),[2.5,97.5]),
             dropWorst=100*np.sort(x)[1:].mean(),dropBest=100*np.sort(x)[:-1].mean(),
             saved=100*np.maximum(new,0).mean(),given=100*np.maximum(-new,0).mean())


def study(db):
    for tag in ('dip','confirm'):
        r = walk(db,tag)
        recovery(db,r,tag)
        pairs(db,r,tag)
        if tag=='dip':
            risks(db,r)
            panic(db,r,tag)
    r = walk(db,'fresh',seeds=(10711,53291),shift=211009,controls=False)
    panic(db,r,'fresh')
