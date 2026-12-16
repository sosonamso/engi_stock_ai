"""Economics of entering at the rim. Decisions and barrier order use daily bars."""
from dataclasses import replace
import numpy as np
from .bars import calendar
from .cup import scan,take,annotate,sector_up
from .walk import FIXED,HARD
from .measure import stats,band
from .formation import PERIODS
from ..data import C
from ..evaluate import emit
from ..lead.signals import leadership
from ..lead.tickets import Lines, Terms, paths
from ..rebuild.validation import circular_sum
from ..pullback.outcomes import play


def trigger(db,cups):
    e=cups.e
    seed=db.tape[db.lut[e.t,e.sid],C]
    price=e.peak*1.001
    return Lines(price,np.minimum(price*1.015,seed*1.05),
                 e.peak*(1.-cups.geometry['handle'])*.997,e.peak)


def cases():
    fast=Terms(reclaim=False)
    for name,days,gain,stop in [('swing',10,.08,.04),('slower',20,.15,.07),('base',40,.15,.07)]:
        up=replace(FIXED,days=days,gain=gain,stop=stop)
        pivot=replace(fast,days=days,gain=gain,stop=stop)
        opts=dict(pivot=pivot,optimistic=replace(pivot,reverse=True),
                  hard=replace(pivot,slip=.002,through=.002,extra=.002,cut=1.))
        if days==10:
            opts.update(one=replace(pivot,wait=1),structure=replace(pivot,structural=True,ratio=2.),
                        fail=replace(pivot,fail=True),time=replace(pivot,gain=100.))
        yield name,up,opts


def paired(e,span,flag,horizon,outs,control='open',reps=4000):
    a,b=span
    active=flag&(e.t>=a)&(e.t+horizon<=b)
    if active.sum()<10:return []
    tags=list(outs)
    j=tags.index(control)
    assert all(np.all(z.mature[active]) for z in outs.values())
    x=np.zeros((b-a+1,1+len(tags)))
    np.add.at(x,e.t[active]-a,np.column_stack([np.ones(active.sum()),
              *(np.where(z.fill[active],z.net[active]*100,0.) for z in outs.values())]))
    avg=x[:,1:].sum(0)/active.sum()
    gap=avg-avg[j]
    ret=[]
    for d in (20,60):
        if d>len(x):continue
        sims=circular_sum(x,d,reps,19731+a+d)
        sims=sims[sims[:,0]>0]
        if len(sims)<.9*reps:continue
        v=sims[:,1:]/sims[:,:1]
        joint,single=band(v-v[:,j:j+1],gap)
        lo,hi=np.quantile(v,[.025,.975],axis=0)
        ret.extend(dict(mode=k,control=control,orders=active.sum(),block=d,delta=gap[i],
                        interval=[lo[i],hi[i]],mean=avg[i],joint=joint[:,i],marginal=single[:,i])
                   for i,k in enumerate(tags))
    return ret


def audit(db,cups,name):
    # Only the designated shape and its nested variants are order candidates.
    book=cups.cut(cups.mask['strict'])
    e=book.e
    levels=trigger(db,book)
    for which,up,opts in cases():
        horizon=max(r.maturity for r in opts.values())
        allrows=book.mask['strict']
        outs={'open':play(db,e,up)}
        meta={}
        for k,r in opts.items():
            outs[k],meta[k]=paths(db,e,levels,r,allrows)
        if which=='swing':
            outs['openHard']=play(db,e,HARD)
            outs['openTime']=play(db,e,replace(up,gain=100.))
        for period,years in PERIODS.items():
            span=a,b=db.span(*years)
            for group in ('strict','quiet','strong','elite','peer','active'):
                if group!='strict' and (which=='base' or period not in ('whole','test','since')):continue
                flag=book.mask[group]
                done=flag&(e.t>=a)&(e.t+horizon<=b)
                info=dict(group=name,period=period,subset=group,rule=which)
                modes=list(outs) if group=='strict' else ['open','pivot','hard']
                for k in modes:
                    res=stats(e,outs[k],flag,span,horizon,ci=group=='strict' and k in ('open','pivot'))
                    fields={}
                    if k in meta and res['n']>=10:
                        q=meta[k]
                        filled=done&outs[k].fill
                        fields=dict(ambiguous=(filled&q['unsure']).sum(),intraday=(filled&q['late']).sum(),
                                    wait=(q['entry'][filled]-e.t[filled]).mean(),
                                    risk=q['risk'][filled].mean()*100,
                                    canceled={l:(q['reason'][done]==l).sum() for l in
                                              ('cap','adjust','gap','locked','expired','lost')})
                        assert res['n']+sum(fields['canceled'].values())==res['completed']
                    emit('mxPivot',mode=k,**info,**res,**fields)
                if group!='strict':continue
                for pair in paired(e,span,flag,horizon,outs):
                    emit('mxPivotDelta',**info,**pair)


def study(db):
    tr=leadership(db)
    cal=calendar(db.dates)
    sector=sector_up(db)
    for week in (False,True):
        cups=take(annotate(scan(db,tr.valid,cal,week),tr,sector,db))
        audit(db,cups,'week' if week else 'day')
