"""Opportunity cost of keeping one seat, price limits, and calendar sensitivity."""
from dataclasses import replace
import math
import numpy as np

from ..account import BASE, Costs, Lot
from ..data import O,C,L,RAW,SEG
from ..evaluate import emit
from ..joint.accounts import effects
from ..pullback.book import DipLot, instructions, simulate
from ..pullback.outcomes import PRIMARY, play
from ..pullback.report import STRESS
from ..rebuild.book import TESTS, Strategy, replay
from ..rebuild.settlement import reconcile
from ..rebuild.validation import circular_sum,monthly
from ..shortlist import prepare
from .industry import tags,plan
from .replica import calendar
from .risk import details
from .signals import leadership,inverse,retests
from .statistics import event_summary, observed


def schedule(db,span,top,e,orders,rule,side=True):
    """Make a capacity ledger, then require full-size replay to reproduce EVERY offer.

    Unit lots are enough to decide when each seat becomes free. This is valid for
    the two fixed rules (no partial sales). A rejected order due to size in the
    cash ledger would invalidate this comparison and must terminate the run.
    """
    if rule.order!='open' or rule.lag!=1 or BASE.levels!=((1.15,1.),):
        raise ValueError('requires next open and one exit')
    a,b=span
    main=[[] for _ in db.dates]
    picks=[[] for _ in db.dates]
    held={}
    fills={}
    costs=Costs(slip=rule.slip,through=rule.through,cut=rule.cut)
    for t in range(a,b+1):
        s=t-1
        if s>=a:
            # Complete the queue using yesterday's information before seeing a price.
            busy=set(held)
            opened=sum(isinstance(v,DipLot) for v in held.values())
            space=9-(len(held)-opened)
            assert space>=0 and opened<=1
            for i in top[s]:
                if not space:
                    break
                k=db.sid[i]
                if k not in busy:
                    busy.add(k)
                    main[s].append(i)
                    space-=1
            if side and not opened:
                for j in orders[s]:
                    if e.sid[j] not in busy:
                        picks[s].append(j)
                        break
            queue=[(i,None) for i in main[s]]+[(e.ix[j],j) for j in picks[s]]
            assert len(queue)+len(held)<=10
            for i,j in queue:
                k=db.sid[i]
                assert db.t[i]==s and k not in held
                p=db.tape[db.lut[s,k]]
                q=db.tape[db.lut[t,k]]
                ceiling=p[C]*(1+(.05 if j is None else rule.cap))
                raw=ceiling*p[RAW]/p[O] if j is None else ceiling*(p[RAW]/p[O])
                if (p[SEG]==q[SEG] and 0<q[O]<=ceiling and q[RAW]<=raw
                    and math.isclose(p[RAW]/p[O],q[RAW]/q[O],rel_tol=1.e-6)):
                    held[k]=(Lot(db,i,t,q,1,BASE,costs) if j is None else
                             DipLot(db,i,t,q,1,rule,e.peak[j]))
        for k,lot in list(held.items()):
            done=lot.update(t,t==b)
            if done:
                fills[done.ix]=(done.end,done.reason,done.pnl,isinstance(lot,DipLot))
                del held[k]
    assert not held
    return main,picks,fills


def reserve(db,span,top,e,orders,rule,out,side=True):
    main,picks,fills=schedule(db,span,top,e,orders,rule,side)
    r,a=simulate(db,span,main,e,picks,'last',rule,out)
    assert sum(len(x) for x in main)+sum(len(x) for x in picks)==r.offered
    assert set(fills)=={f.ix for f in r.trades}
    for f in r.trades:
        end,reason,pnl,_=fills[f.ix]
        assert (f.end,f.reason)==(end,reason) and abs(f.pnl-pnl)<1.e-8
    extra=[f for f in r.trades if fills[f.ix][3]]
    assert len(extra)==a['pulls']
    cash=sum(u.proceeds-u.cost for u in extra)
    return r,dict(offeredPull=sum(map(len,picks)),pulls=len(extra),
                  targets=a['pullWon'],checked=a['checked'],
                  gate=sum(db.allowed[db.t[f.ix]] for f in extra),amount=cash)


def calendar_stress(db,r,base):
    """Keep original entries, remove selected realized log-return differences."""
    a=r.t0
    gap=np.log1p(r.series())-np.log1p(base.series())
    dates=db.dates[a:a+len(gap)]
    def period(size):
        keys=np.asarray([int(d[:size]) for d in dates])
        stamps,idx=np.unique(keys,return_inverse=True)
        sums=np.bincount(idx,weights=gap)
        def grow(x):
            return 100*np.expm1(x/r.length)
        return dict(n=len(sums),won=(sums>1.e-10).sum(),best=stamps[sums.argmax()],
                    without=grow(sums.sum()-sums.max()),worst=stamps[sums.argmin()],
                    top3=grow(sums.sum()-np.sort(sums)[-3:].sum()),
                    by=(100*np.expm1(sums)).tolist() if size==4 else [])
    return dict(relative=100*np.expm1(gap.sum()/r.length),byYear=period(4),byMonth=period(6))


def ledger(db,span,name,plans,e,picks,case,rule,out):
    books={}
    pairs=[]
    for policy in ['B','low']+(['bothOrder'] if name=='test' else []):
        top=plans[policy]
        ref=replay(db,Strategy(top),span,TESTS['capped' if case=='hard' else 'strict'])
        reconcile(db,ref,TESTS['capped' if case=='hard' else 'strict'])
        books[policy]=ref
        emit('ldReserve',period=name,case=case,mode=policy,pulls=0,amount=0,
             month=monthly(db,ref),**details(ref))
        if policy!='B':
            pairs.append((policy,'B' if policy=='low' else 'low'))
        if policy=='bothOrder':
            continue
        for mode,side in [('Cash',False),('Seat',True)]:
            label=policy+mode
            rr,attr=reserve(db,span,top,e,picks,rule,out,side)
            books[label]=rr
            emit('ldReserve',period=name,case=case,mode=label,**attr,
                 month=monthly(db,rr),**details(rr))
            pairs.append((label,policy))
            if side:
                pairs.append((label,policy+'Cash'))
    mat=np.column_stack([np.log1p(r.series()) for r in books.values()])
    for d in (20,60):
        for v in effects(mat,books['B'].length,list(books),pairs,d,5000):
            emit('ldReserveCI',period=name,case=case,block=d,**v)
    for label,control in pairs:
        emit('ldRelative',period=name,case=case,mode=label,control=control,
             **calendar_stress(db,books[label],books[control]))


def matched(e,ref,out,flag,span):
    inside,base=observed(e,ref,span)
    _,result=observed(e,out,span)
    take=inside & flag & base.mature & result.mature
    f=base.fill&take
    g=result.fill&take
    delta=np.where(g,result.net,0.)-np.where(f,base.net,0.)
    if not take.any():
        return {}
    x=np.zeros((span[1]-span[0]+1,2))
    np.add.at(x,e.t[take]-span[0],np.column_stack([np.ones(take.sum()),100*delta[take]]))
    d=circular_sum(x,20,5000,14154+span[0])
    valid=d[:,0]>0
    return dict(count=take.sum(),common=(f&g).sum(),missed=(f&~g).sum(),added=(g&~f).sum(),
                missedEV=100*ref.net[f&~g].mean() if (f&~g).any() else None,
                orderDelta=x[:,1].sum()/take.sum(),orderCI=np.percentile(d[valid,1]/d[valid,0],[2.5,97.5]))


def study(db):
    tr=leadership(db)
    p=retests(db,tr,inverse(db))
    sector,flags=tags(db)
    sel=p.masks['quiet'] & flags['peers'][1][p.e.ix]
    # Only study fixed nominees from here on.
    e=p.e.subset(sel)
    nominated=np.ones(len(e),bool)
    plans=plan(db,prepare(db),sector,flags)
    picks=instructions(db,e,nominated,p.rank[sel])
    spans=calendar(db)
    del spans['bridge']
    now=db.tape[db.lut[e.t,e.sid],C]
    later=db.tape[db.lut[np.minimum(db.days-1,e.t+1),e.sid],O]
    gap=later/now-1
    support=db.tape[db.lut[e.t[:,None]+np.arange(-2,1),e.sid[:,None]],L].min(1)*.997
    specs=dict(base=(PRIMARY,None),cap1=(replace(PRIMARY,cap=.01),None),
               cap0=(replace(PRIMARY,cap=0.),None),bid1=(replace(PRIMARY,order='limit',discount=.01),None),
               bid2=(replace(PRIMARY,order='limit',discount=.02),None),low3=(PRIMARY,support),
               pivot=(PRIMARY,p.pivot[sel]*.997),ten=(replace(PRIMARY,gain=.10),None),
               twelve=(replace(PRIMARY,gain=.12),None))
    ref=play(db,e)
    for mode,(rule,sup) in specs.items():
        out=play(db,e,rule,support=sup)
        stress=play(db,e,replace(rule,slip=.002,through=.002,cut=1.,extra_stop=.002),support=sup)
        for pr,span in spans.items():
            hard=event_summary(e,stress,nominated,span,ci=False)
            emit('ldQuote',period=pr,mode=mode,stress=hard.get('ev'),
                 **event_summary(e,out,nominated,span),**matched(e,ref,out,nominated,span))
    for name,span in spans.items():
        for label,keep in [('lower',gap<=0),('mild',(gap>0)&(gap<=.01)),('high',gap>.01)]:
            emit('ldGap',period=name,mode=label,**event_summary(e,ref,keep,span,ci=False))
        for case,rule in [('base',PRIMARY),('hard',STRESS['hard'])]:
            ledger(db,span,name,plans,e,picks,case,rule,play(db,e,rule))
