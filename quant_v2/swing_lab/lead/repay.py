"""Falsification of a ten-day time exit on the already selected entrants."""
from dataclasses import replace
import numpy as np
from ..data import C
from ..evaluate import emit
from ..joint.accounts import effects
from ..pullback.book import instructions, simulate
from ..pullback.outcomes import PRIMARY, play
from ..rebuild.validation import circular_sum, monthly
from ..shortlist import prepare
from ..stages import low_atr
from .counter import FIXED
from .distance import payoff, summary
from .explain import costlier
from .overlay import reserve, schedule, calendar_stress
from .paired import classify
from .risk import details
from .signals import leadership, inverse, retests
from .statistics import event_summary


TIME=replace(FIXED,gain=100.)
NAMES=('main','repeat','third','fourth','linear','core')
ALTERNATIVES=dict(peak=PRIMARY,free10=TIME,free20=replace(TIME,days=20),
                  thirty=replace(FIXED,gain=.30,days=20))


def joint_delta(db,e,picks,span,pr,outputs,reps=5000):
    """One calendar draw for every model x exit vs +8. Same completed rows."""
    a,b=span
    base=outputs['fixed']
    u=(e.t>=a)&(e.t+20<=b)&base.fill
    modes=[k for k in NAMES if (picks[k]&u).sum()>=10]
    if not modes:
        return
    j=len(ALTERNATIVES)
    v=np.zeros((b-a+1,len(modes),j+1))
    for i,mode in enumerate(modes):
        use=u&picks[mode]
        np.add.at(v[:,i,0],e.t[use]-a,1.)
        for col,key in enumerate(ALTERNATIVES,1):
            alt=outputs[key]
            assert alt.fill[use].all()
            np.add.at(v[:,i,col],e.t[use]-a,100*(alt.net[use]-base.net[use]))
    def mean(z):
        return z[...,1:]/z[...,:1]
    point=mean(v.sum(0))
    for d in (20,60):
        m=circular_sum(v.reshape(len(v),-1),d,reps,136591+a+d).reshape(reps,len(modes),j+1)
        good=(m[:,:,0]>0).all(axis=1)
        if good.sum()<.9*reps:
            continue
        sims=mean(m[good])
        sd=sims.std(0,ddof=1)
        margin=sd*np.quantile((np.abs(sims-point)/np.maximum(sd,1.e-9)).max((1,2)),.95)
        for i,k in enumerate(modes):
            emit('ldTimeCI',period=pr,block=d,mode=k,estimates=j*len(modes),
                 point=point[i],lo=point[i]-margin[i],hi=point[i]+margin[i],reps=good.sum())


def compare(db,e,picks,periods):
    terms=dict(**ALTERNATIVES,fixed=FIXED,hard=costlier(TIME),delay=replace(TIME,lag=2),
               worst=replace(TIME,worst_bar=True),short=replace(TIME,stop=.03))
    out={k:play(db,e,r) for k,r in terms.items()}
    for pr,span in periods.items():
        modes={k:picks[k] for k in NAMES}
        for k in ('core','main'):
            for j in (True,False):
                modes[k+('_on' if j else '_off')]=picks[k]&(db.allowed[e.t]==j)
        for k,sel in modes.items():
            for case in ['free10','fixed']+(['hard','delay','worst','short'] if k in ('core','main') else []):
                stat=event_summary(e,out[case],sel,span,20)
                if stat['n']<10:
                    stat={i:stat[i] for i in ('signals','completed','n')}
                else:
                    stat.update(summary(db,e,sel,out[case],span,20))
                emit('ldTime',period=pr,mode=k,case=case,**stat)
            fixed=out['fixed']
            adj=sel&(e.t+20<=span[1])
            emit('ldTimeMove',period=pr,mode=k,**payoff(e,fixed,out['free10'],adj,span))
        joint_delta(db,e,picks,span,pr,out)
    return out


def shuffle(keep,bands,rng):
    a=keep.copy()
    for ix in bands:
        a[ix]=keep[rng.permutation(ix)]
    return a


def removal(db,e,rank,top,selection,span,base,rule,out):
    """Hindsight falsification only. Lose initial book's top trades and rerun."""
    bids=instructions(db,e,selection,rank)
    _,pick,_=schedule(db,span,top,e,bids,rule)
    signal={e.ix[j]:j for row in pick for j in row}
    wins=[(f.proceeds-f.cost,signal[f.ix]) for f in base.trades if f.ix in signal and f.proceeds>f.cost]
    wins.sort(reverse=True)
    for n in (1,3,5):
        if n>len(wins):
            continue
        mask=selection.copy()
        mask[[j for v,j in wins[:n]]]=False
        orders=instructions(db,e,mask,rank)
        book,m=reserve(db,span,top,e,orders,rule,out)
        yield dict(omitted=n,amountLost=sum(v for v,j in wins[:n]),**details(book),**m)


def permutation(db,e,rank,top,take,span,ref,rule,out,reps):
    """Preserve selection count among each calendar/year/risk/distance stratum."""
    dist=e.peak/db.tape[db.lut[e.t,e.sid],C]-1.
    labels=(db.year[e.t]*10+np.digitize(dist,[.08+1.e-10,.15+1.e-10])*2
            +(db.x[e.ix,32]>.045).astype(int))
    keep=(e.t>=span[0])&(e.t<span[1])
    strata=[np.flatnonzero(keep&(labels==k)) for k in np.unique(labels[keep])]
    dyn=[x for x in strata if 0<take[x].sum()<len(x)]
    rng=np.random.default_rng(418055+span[0])
    def stat(book):
        z=book.metrics()
        return np.array([z['cagr'],z['dd']])
    results=[]
    for _ in range(reps):
        flags=shuffle(take,dyn,rng)
        assert flags.sum()==take.sum()
        rr,_=reserve(db,span,top,e,instructions(db,e,flags,rank),rule,out)
        results.append(stat(rr))
    vals=np.array(results)
    m=stat(ref)
    return dict(n=take[keep].sum(),pool=keep.sum(),movable=sum(take[ix].sum() for ix in dyn),
                reps=reps,obs=m,bounds=np.percentile(vals,[5,50,95],axis=0),
                asGood=(vals>=m-1.e-8).sum(0))

def accounts(db,e,rank,picks,plans,span,pr,reps=180):
    for case,r in [('base',TIME),('hard',costlier(TIME))]:
        books={}
        pairs=[]
        rules=dict(time=r,fixed=replace(r,gain=.08),peak=replace(r,gain=.08,reclaim=True))
        paths={k:play(db,e,v) for k,v in rules.items()}
        for base,top in plans.items():
            def record(label,book,stat):
                books[label]=book
                emit('ldTimeBook',period=pr,case=case,mode=label,**details(book),**stat,
                     month=monthly(db,book) if case=='base' and pr in ('test','since') else [])
            main=instructions(db,e,picks['main'],rank)
            ref,_=simulate(db,span,top,e,main,'B',r,paths['time'])
            record(base,ref,dict(pulls=0,amount=0.))
            if base=='low':
                pairs.append((base,'B'))
            options={'cash':('main','time'),'fixed':('main','fixed'),'peak':('main','peak'),
                     **{name:(name,'time') for name in NAMES}}
            for tag,(name,exit_) in options.items():
                if case=='hard' and tag not in ('main','fixed','core','cash'):
                    continue
                label=base+'_'+tag
                orders=instructions(db,e,picks[name],rank)
                z,s=reserve(db,span,top,e,orders,rules[exit_],paths[exit_],tag!='cash')
                record(label,z,s)
                pairs.append((label,base))
                if tag!='main':
                    pairs.append((base+'_main',label))
                if tag=='main' and case=='base' and pr in ('since','test'):
                    for v in removal(db,e,rank,top,picks[name],span,z,r,paths[exit_]):
                        emit('ldTimeOmit',period=pr,mode=label,**v)
                    if base=='low':
                        v=permutation(db,e,rank,top,picks[name],span,z,r,paths[exit_],reps)
                        emit('ldTimeNull',period=pr,mode=label,**v)
            if base=='low':
                pairs.append(('low_main','B'))
        mat=np.column_stack([np.log1p(r.series()) for r in books.values()])
        for d in (20,60):
            for v in effects(mat,ref.length,list(books),pairs,d,5000):
                emit('ldTimeBookCI',period=pr,case=case,block=d,**v)
        for mode,control in pairs:
            if mode in ('B_main','low_main') and control in ('B','low','low_cash','B_cash'):
                emit('ldTimeYears',period=pr,case=case,mode=mode,control=control,
                     **calendar_stress(db,books[mode],books[control]))


def study(db):
    tr=leadership(db)
    p=retests(db,tr,inverse(db))
    core,picks,_=classify(db,tr,p)
    e=p.e.subset(core)
    spans=dict(test=db.span(2024,2026),since=db.span(2020,2026),prior=db.span(2020,2023))
    compare(db,e,picks,spans)
    top=prepare(db)
    for pr,span in spans.items():
        accounts(db,e,p.rank[core],picks,dict(B=top,low=low_atr(db,top)),span,pr)
