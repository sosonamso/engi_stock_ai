"""Factorial horizon risk challenge and matched negative controls for daily cups."""
from itertools import product
from dataclasses import replace
import numpy as np
from .cup import take,scan
from .bars import calendar
from .formation import PERIODS
from .measure import band,stats
from .cuptrades import trigger
from .bqueue import contrast,account_metrics
from .walk import SPANS
from ..evaluate import emit
from ..lead.signals import leadership
from ..lead.trigger import book
from ..lead.tickets import paths,Terms
from ..pullback.book import instructions
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.book import TESTS,replay,Strategy
from ..rebuild.validation import circular_sum

FAST=Terms(reclaim=False)
SLOW=replace(FAST,gain=.15,stop=.07,days=20)
HARD=replace(SLOW,slip=.002,through=.002,cut=1.,extra=.002)
KEYS=list(product([10,20],[.08,.15],[.04,.07]))


def grid(db,c):
    """All cells use the 24-session availability requirement, even fast exits."""
    e=c.e
    lines=trigger(db,c)
    values=[]
    rules=[]
    for d,u,r in KEYS:
        rule=replace(FAST,days=d,gain=u,stop=r)
        out,_=paths(db,e,lines,rule,c.mask['strict'])
        rules.append(rule)
        values.append(out)
    reference=values[-1]
    for z in values:
        np.testing.assert_array_equal(z.fill[reference.mature],reference.fill[reference.mature])
    w=np.asarray(KEYS)
    half=np.where(w>w.min(0),.25,-.25)
    diff=np.column_stack([np.eye(8)[:,1:]-np.eye(8)[:,:1],half])
    for period,years in PERIODS.items():
        a,b=span=db.span(*years)
        for rule,z in zip(rules,values):
            emit('mxCell',period=period,horizon=rule.days,take=rule.gain*100,stopLine=rule.stop*100,
                 **stats(e,z,c.mask['strict'],span,24,ci=rule in (FAST,SLOW)))
        use=(e.t>=a)&(e.t+24<=b)&reference.fill
        if use.sum()<10:continue
        data=np.zeros((b-a+1,9))
        np.add.at(data,e.t[use]-a,np.column_stack([np.ones(use.sum()),
                   *(100*z.net[use] for z in values)]))
        center=data[:,1:].sum(0)@diff/use.sum()
        for d in (20,60):
            sims=circular_sum(data,d,4000,41721+d+a)
            sims=sims[sims[:,0]>0]
            delta=(sims[:,1:]/sims[:,:1])@diff
            joint,single=band(delta,center)
            emit('mxFactor',period=period,n=use.sum(),block=d,delta=center,
                 joint=joint,marginal=single)
    for year in range(2012,2027):
        span=db.span(year,year)
        for key,out in [('fast',values[0]),('slow',reference)]:
            emit('mxPayoutYear',mode=key,year=year,
                 **stats(e,out,c.mask['strict'],span,24,ci=False))
    for period,years in PERIODS.items():
        for label,gate in [('active',db.allowed[e.t]),('paused',~db.allowed[e.t])]:
            emit('mxTape',mode=label,period=period,
                 **stats(e,reference,gate,db.span(*years),24))


def neighbors(db,tr,raw,strict):
    """Use raw non-strict same-day peers as of each strict nomination.
    No fill, exit or future event is a matching variable.
    """
    e=raw.e
    t=raw.e.t
    g=raw.geometry
    risk=np.column_stack([db.z[e.ix][:,[2,3,32,44]]*.5,tr.score[e.ix],g['handle']/.10,
                          (g['close']-.94)/.06])
    controls=trigger(db,raw)
    valid=controls.price<=controls.cap
    mapping={int(i):j for j,i in enumerate(e.ix)}
    pairs=[]
    distances=[]
    for idx in strict.e.ix:
        i=mapping[int(idx)]
        assert raw.mask['strict'][i]
        peers=np.arange(*np.searchsorted(t,[t[i],t[i]+1]))
        peers=peers[(valid[peers]==valid[i])&~raw.mask['strict'][peers]]
        if len(peers)<3:continue
        dist=np.sqrt(np.square(risk[peers]-risk[i]).mean(1))
        j=dist.argsort(kind='stable')[:3]
        pairs.append([i,*peers[j]])
        distances.append(dist[j].mean())
    return np.asarray(pairs,int),np.asarray(distances)


def linked(db,tr,raw,strict):
    ix,dist=neighbors(db,tr,raw,strict)
    e=raw.e
    li=trigger(db,raw)
    selection=np.zeros(len(e),bool)
    selection[ix.ravel()]=True
    time=e.t[ix[:,0]]
    assert np.all(e.t[ix]==time[:,None])
    for k,r in [('fast',FAST),('slow',SLOW),('hard',HARD)]:
        z,_=paths(db,e,li,r,selection)
        paired=np.stack([np.nan_to_num(z.net[ix]),z.hit[ix],z.fill[ix]],axis=-1)*100
        for p,years in PERIODS.items():
            a,b=db.span(*years)
            total=((strict.e.t>=a)&(strict.e.t+24<=b)).sum()
            for name,q in [('all',np.ones(len(ix),bool)),('near',dist<=.20)]:
                active=(time>=a)&(time+24<=b)&q
                if active.sum()<10:continue
                samples=paired[active]
                w=np.zeros((b-a+1,7))
                np.add.at(w,time[active]-a,np.column_stack([np.ones(active.sum()),
                          samples[:,0],samples[:,1:].mean(1)]))
                # One vote per order. Conditional fill EV disclosed separately.
                def ratio(a):
                    left=a[...,1:4]/a[...,0,None]
                    right=a[...,4:]/a[...,0,None]
                    return left,right
                left,right=ratio(w.sum(0))
                rec=dict(total=total,n=active.sum(),dates=(w[:,0]>0).sum(),distance=dist[active].mean(),
                         cup=left,other=right,delta=left-right)
                if left[2]>0 and right[2]>0:
                    rec.update(filled=[100*left[0]/left[2],100*right[0]/right[2]])
                for d in (20,60):
                    sim=circular_sum(w,d,4000,24402+a+d)
                    v,u=ratio(sim[sim[:,0]>0])
                    rec['ci'+str(d)]=np.percentile(v-u,[2.5,97.5],axis=0)
                emit('mxShapePremium',period=p,group=name,rule=k,**rec)


def portfolios(db,tr,strict):
    e=strict.e
    lines=trigger(db,strict)
    top=prepare(db)
    low=low_atr(db,top)
    blank=[[] for _ in top]
    main=instructions(db,e,strict.mask['strict'],tr.score[e.ix])
    for k,r in [('fast',FAST),('slow',SLOW),('hard',HARD)]:
        z,detail=paths(db,e,lines,r,strict.mask['strict'])
        test=TESTS['capped' if k=='hard' else 'strict']
        for p,years in SPANS.items():
            span=db.span(*years)
            results={}
            for name,rows in [('B',top),('low',low),('solo',blank)]:
                if name!='solo':
                    ref=replay(db,Strategy(rows),span,test)
                    results[name]=ref
                    emit('mxLedger',period=p,mode=name,group='pivot',rule=k,**account_metrics(db,ref))
                alt,s=book(db,span,rows,e,lines,main,r,z,detail)
                results[name+'Cup']=alt
                emit('mxLedger',period=p,mode=name+'Cup',group='pivot',rule=k,
                     **account_metrics(db,alt),**s)
            contrast(results,[('BCup','B'),('lowCup','low')],p,'pivot_'+k)


def study(db):
    tr=leadership(db)
    raw=scan(db,tr.valid,calendar(db.dates))
    frame=take(raw)
    strict=frame.cut(frame.mask['strict'])
    grid(db,strict)
    linked(db,tr,raw,strict)
    portfolios(db,tr,strict)
