"""Replication of the fixed industry-conditioned retest on an earlier listing.

All follow-up estimates are explicitly exploratory. No orders leave the lab.
"""
from dataclasses import replace
import numpy as np

from ..data import O,C,H,L,VOL
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.validation import circular_sum, monthly
from ..rebuild.book import TESTS,Strategy,replay,record
from ..rebuild.settlement import reconcile
from ..pullback.outcomes import play, PRIMARY
from ..pullback.report import STRESS
from ..pullback.book import simulate, instructions, gap
from .signals import leadership, retests, inverse
from .statistics import event_summary, family_bounds, samples, contrast, observed
from .industry import tags


def calendar(db):
    dates = np.array(db.dates)
    def when(left,right='20261214'):
        ix = np.flatnonzero((dates >= left)&(dates <= right))
        return int(ix[0]),int(ix[-1])
    return dict(vintage=when('20180301','20201130'),pre=when('20210101','20231231'),
                test=when('20240101'),pool=when('20210101'),full=when('20180301'),
                bridge=when('20201201','20201231'))


def omit(v,keys):
    """Remove one entire cluster, chosen to be maximally favorable to results."""
    label = np.unique(keys,return_inverse=True)[1]
    n = np.bincount(label)
    total = np.bincount(label,weights=v)
    best = total.argmax()
    rest = (v.sum()-total)/np.maximum(1,len(v)-n)
    return dict(groups=len(n),largest=n.max(),remove=n[best],
                removed=total[best],left=rest[best] if len(n)>1 else None,
                min=rest.min() if len(n)>1 else None,max=rest.max() if len(n)>1 else None)


def concentration(db,e,out,sel,sector,span,pr):
    window,res = observed(e,out,span)
    ii = window & res.fill & sel
    n = ii.sum()
    if n<10:
        return
    t = e.t[ii]
    val = 100*out.net[ii]
    months = np.array([int(db.dates[j][:6]) for j in t])
    group = sector[e.ix[ii]]
    assert (group>=0).all()
    cluster = {k:omit(val,g) for k,g in [('day',t),('month',months),('year',db.year[t]),
        ('industry',group),('ticker',e.sid[ii])]}
    emit('ldFocus',period=pr,n=n,ev=val.mean(),by=cluster,
         trimmed=[np.sort(val)[:-cut].mean() for cut in [1,3,5,10] if n>cut],
         cap12=np.clip(val,-12,12).mean(),median=np.median(val),
         upTail=(val>=8).sum(),lowTail=(val<=-6).sum())


def interaction(e,out,span,cells):
    """Dry difference inside strong industries minus dry difference outside."""
    a,b = span
    window,res = observed(e,out,span)
    z = np.zeros((b-a+1,4,3))
    for col,mask in enumerate(cells):
        ii = window & mask & res.fill
        np.add.at(z[:,col],e.t[ii]-a,np.column_stack([np.ones(ii.sum()),res.net[ii],res.hit[ii]]))
    def stats(q):
        x = 100*q[...,1:]/np.maximum(q[...,:1],1.)
        return np.stack([x[...,0,:]-x[...,1,:],x[...,0,:]-x[...,2,:],
                         x[...,2,:]-x[...,3,:],x[...,0,:]-x[...,1,:]-x[...,2,:]+x[...,3,:]],axis=-2)
    result=dict(n=z[:,:,0].sum(0),effects=stats(z.sum(0)))
    for days in (20,60):
        draw=circular_sum(z.reshape(len(z),-1),days,6000,97831+a+days).reshape(-1,4,3)
        keep=(draw[:,:,0]>0).all(1)
        if keep.mean()>.85:
            result['ci'+str(days)]=np.percentile(stats(draw[keep]),[2.5,97.5],axis=0)
    return result


def adjusted(db,pat,out,leader,measured,span):
    """Descriptive within-quarter linear contrast on the *same* quiet events.
    Adjust only for known prices, risk and market conditions. Leave dates
    together in an influence-function block resample. No use in selection.
    """
    e = pat.e
    a,b = span
    window,res=observed(e,out,span)
    use = window & res.fill & pat.masks['quiet'] & measured
    t,ix=e.t[use],e.ix[use]
    if len(t)<60 or leader[use].sum()<10:
        return dict(n=len(t))
    p=db.tape[db.lut[t,e.sid[use]],C]
    q=np.array([int(db.dates[i][:4])*4+(int(db.dates[i][4:6])-1)//3 for i in t])
    quarter=(q[:,None]==np.unique(q)).astype(float)
    x=np.column_stack([quarter,db.x[ix,32],db.x[ix,44],db.breadth[t],t-e.origin[use],
                       pat.rank[use],e.peak[use]/p-1,p/pat.pivot[use]-1])
    g=leader[use].astype(float)
    residual=g-x@np.linalg.lstsq(x,g,rcond=None)[0]
    scale=residual@residual
    if scale<1.e-6:
        return dict(n=len(t))
    y=100*np.column_stack([res.net[use],res.hit[use]])
    beta=(residual@y)/scale
    x=np.column_stack([x,g])
    err=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    z=np.zeros((b-a+1,2))
    np.add.at(z,t-a,residual[:,None]*err/scale)
    result=dict(n=len(t),leaders=int(g.sum()),terms=x.shape[1],coef=beta)
    for d in (20,60):
        draw=circular_sum(z,d,6000,72191+a+d)
        result['ci'+str(d)]=np.percentile(draw+beta,[2.5,97.5],axis=0)
    return result


def event_masks(db,tr,rev,p,flags):
    e = p.e
    mapped,strong=flags['peers']
    known = mapped[e.ix]
    lead = strong[e.ix]
    f=p.masks
    sel=f['quiet']&lead
    ordinary=known&~lead
    start=rev[e.origin,e.sid]
    assert (start>=0).all()
    return dict(core=sel,other=f['quiet']&ordinary,unknown=f['quiet']&~known,
                loud=f['normal']&lead,common=f['normal']&ordinary,
                noVolume=f['power']&lead,noTrend=f['dry']&lead,
                justLead=lead,quiet=f['quiet'],all=f['all'],launch=f['quiet']&strong[start],
                repeat=sel&strong[start],front=sel&tr.trend[e.ix],
                weak=sel&~db.allowed[e.t],open=sel&db.allowed[e.t])


def signals(db,tr,rev,pat,row,masks,sector):
    e = pat.e
    o = play(db,e)
    sets=event_masks(db,tr,rev,pat,masks)
    chosen=sets['core']
    cases=dict(base=PRIMARY,short=STRESS['stop3'],wide=STRESS['stop5'],hard=STRESS['hard'],
               late=STRESS['late'],ceiling=STRESS['cap0'],fixed=STRESS['fix8'],
               sell6=STRESS['sixThree'],short6=replace(STRESS['sixThree'],reclaim=False),
               fixed3=replace(STRESS['fix8'],stop=.03),fixed5=replace(STRESS['fix8'],stop=.05),
               longer=STRESS['h20'],optimistic=STRESS['optimistic'],worst=STRESS['stressLow'])
    masks0,lead=masks['peers']
    matrix={k:play(db,e,v) if k!='base' else o for k,v in cases.items()}
    for pr,span in row.items():
        a,b=span
        valid=(db.t>=a)&(db.t<=b)
        emit('ldSpan',period=pr,first=db.dates[a],last=db.dates[b],days=b-a+1,all=valid.sum(),
             mapped=(valid&masks0).sum(),leaders=(valid&lead).sum())
        if pr=='bridge':
            continue
        bank={}
        for key,flag in sets.items():
            score=event_summary(e,o,flag,span)
            emit('ldLink',mode=key,period=pr,**score)
            bank[key]=samples(e,o,flag,span)[:,3:]
        for length in (20,60):
            family_bounds(pr,bank,span,length)
        for key,rule in cases.items():
            emit('ldLinkCase',period=pr,mode=key,
                 **event_summary(e,matrix[key],chosen,span,rule.maturity))
        concentration(db,e,o,chosen,sector,span,pr)
        emit('ldFourCells',period=pr,**interaction(e,o,span,
             [sets[k] for k in ('core','other','loud','common')]))
        emit('ldAdjusted',period=pr,**adjusted(db,pat,o,lead[e.ix],masks0[e.ix],span))
        for k in ('all','power','quiet'):
            sub=pat.masks[k]
            z=samples(e.subset(sub),o.subset(sub),chosen[sub],span)
            emit('ldWithin',period=pr,mode=k,**contrast(z,span))
    # No forced end-of-December cuts in annual attribution of a continuous study.
    a,b=row['full']
    for y in range(2018,2027):
        win=(db.year[e.t]==y)&chosen
        emit('ldYear',year=y,**event_summary(e,o,win,(a,b),ci=False))
    return chosen, matrix, cases


def attribution(db,orders,base,priority,book,count,span):
    """Trade source is known at placement. An overlapping B-first name stays B."""
    candidates={v for t in range(span[0],span[1]) for v in orders[t]}
    def is_pull(tr):
        j = tr.ix
        if j not in candidates or priority=='B':
            return False
        return priority!='last' or j not in base[db.t[j]]
    added = [tr for tr in book.trades if is_pull(tr)]
    assert len(added)==count
    other = [tr for tr in book.trades if not is_pull(tr)]
    def total(seq):
        return sum(t.proceeds-t.cost for t in seq)
    live = [t for t in added if db.allowed[db.t[t.ix]]]
    assert abs(total(added)+total(other)-(book.nav[-1]-book.nav[0]))<.1
    return dict(openGate=len(live),openCash=total(live),closedCash=total(added)-total(live),
                extraCash=total(added),remainingCash=total(other))


def accounts(db,pat,sel,outputs,terms,ranges):
    top=prepare(db)
    low=low_atr(db,top)
    picks=instructions(db,pat.e,sel,pat.rank)
    nominations=[[pat.e.ix[j] for j in row] for row in picks]
    for pr,span in ranges.items():
        if pr=='bridge':
            continue
        for key in ('base','hard','short','fixed'):
            r=terms[key]
            books={}
            for name,base,priority in [('B',top,'B'),('low',low,'B'),('solo',top,'dip'),
                  ('Bfill',top,'last'),('pullThenB',top,'first'),
                  ('lowFill',low,'last'),('lowFirstPull',low,'first')]:
                result,data=simulate(db,span,base,pat.e,picks,priority,r,outputs[key])
                ref='low' if name.startswith('low') else 'B'
                if priority=='B':
                    spec=TESTS['capped' if key=='hard' else 'strict']
                    other=replay(db,Strategy(base),span,spec)
                    reconcile(db,other,spec)
                    np.testing.assert_allclose(result.nav,other.nav,rtol=1.e-10,atol=.002)
                books[name]=result
                extra=attribution(db,nominations,base,priority,result,data['pulls'],span)
                vs=gap(result,books[ref]) if priority in ('first','last') else {}
                emit('ldLinkedBook',mode=name,case=key,period=pr,**record(result),**data,**extra,
                     month=monthly(db,result) if key=='base' else [],**vs)
            if key!='base':
                continue
            # Two non-rebalanced cash sleeves. No transfer of proceeds.
            part,_=simulate(db,span,top,pat.e,picks,'dip',r,outputs[key],capital=1.e7)
            for name,base in [('B',top),('low',low)]:
                main=replay(db,Strategy(base),span,TESTS['strict'],capital=9.e7)
                v=part.nav+main.nav
                emit('ldSleeve',mode=name,period=pr,cagr=100*((v[-1]/v[0])**(1/main.length)-1),
                     dd=100*(v/np.maximum.accumulate(v)-1).min(),cash=v[-1],side=part.nav[-1],
                     main=main.nav[-1],n=len(main.trades),pulls=len(part.trades))


def study(db):
    tr=leadership(db)
    rev=inverse(db)
    sector,flags=tags(db)
    pat=retests(db,tr,rev)
    ranges=calendar(db)
    sel,outs,terms=signals(db,tr,rev,pat,ranges,flags,sector)
    accounts(db,pat,sel,outs,terms,ranges)
