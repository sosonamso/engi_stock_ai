"""Incremental utility with a 140-feature control, and capacity-constrained replays."""
import numpy as np
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..lead.context import special
from ..lead.explain import additions,costlier
from ..lead.signals import leadership,retests,inverse
from ..lead.overlay import reserve,calendar_stress
from ..lead.repay import removal
from ..lead.risk import details
from ..rebuild.book import replay,Strategy,TESTS
from ..pullback.book import instructions,simulate
from ..pullback.metrics import auc
from ..pullback.walk import labels,annual
from ..pullback.outcomes import play
from .walk import train,forecasts,FIXED,TIME,SPANS
from .bars import calendar,sequence
from .pixels import pictures,learn_image
from .measure import assessment,choices,offer_comparison,stats
from .bqueue import contrast,account_metrics


def bank(db,tr,pat):
    e=pat.e
    x,seq=special(db,tr,pat)
    ctx,up=additions(db,pat)
    x=np.column_stack([x,ctx])
    cal=calendar(db.dates)
    out,y=labels(db,e,FIXED)
    ref=annual(db,e,x,seq,y,out,FIXED,tag='reference',years=range(2019,2027))
    raw={'reference':ref.raw['joint'][:,0],'linear':ref.raw['linear'][:,0]}
    week=sequence(db,cal,e.ix,'week')
    partial=sequence(db,cal,e.ix,'partial')
    for name,vec in [('weekOnly',week),('replace',week),('partial',partial),
                     ('join',np.concatenate([seq,week],axis=2))]:
        z=train(db,e,out.fill,y,vec,name,x=x if name!='weekOnly' else None)
        raw[name]=z.mean((1,2))[:,0]
    img=pictures(db,cal,e.ix,'week')
    raw['picture']=train(db,e,out.fill,y,img,'picture',kinds=('image',),
                         learner=learn_image).mean((1,2))[:,0]
    for key,mode in [('addWeek','weekOnly'),('addImage','picture'),('split','replace')]:
        raw[key]=.5*(raw['reference']+raw[mode])
    f=forecasts(db,e,out.fill,y,raw)
    np.testing.assert_allclose(f['reference'].p,ref.prob['joint'][:,0],equal_nan=True)
    np.testing.assert_array_equal(f['reference'].pick,ref.raw['joint'][:,0]>=ref.limits[:,2])
    return out,f,up


def wide(db,pat,out,f,up):
    e=pat.e
    m=pat.masks
    groups={'all':m['all'],'core':m['quiet']&up}
    assessment(db,e,out,f,base='reference',groups=groups,yearly=False)
    choices(db,e,out,f,groups,extra=False)
    z=play(db,e,TIME)
    for g,r in groups.items():
        offer_comparison(db,e,z,{k:v.pick&r for k,v in f.items()},'reference',
                         group=g,rule='time')
    for p,yr in SPANS.items():
        a,b=span=db.span(*yr)
        for g,r in {'trend':m['trend'],'power':m['power'],'quiet':m['quiet'],
                    'leaders':up,'quietElse':m['quiet']&~up,'core':groups['core']}.items():
            sel=(e.t>=a)&(e.t+10<=b)&out.fill&r
            for k,v in [('all',None),*f.items()]:
                q=r if v is None else r&v.pick
                area=auc(out.hit[sel],v.p[sel]) if v is not None else None
                obs=stats(e,out,q,span,ci=False)
                free=stats(e,z,q,span,ci=g=='core')
                emit('mxWider',period=p,mode=k,group=g,auc=area,pool=sel.sum(),
                     hit=obs.get('hit'),fixed=obs.get('ev'),free=free)
    return groups['core']


def corebooks(db,top,e,rank,selections,period,span,label):
    baskets={k:instructions(db,e,sel,rank) for k,sel in selections.items()}
    plans={'time':TIME,'fixed':FIXED,'hard':costlier(TIME)}
    for plan,rule in plans.items():
        out=play(db,e,rule)
        books={}
        def push(key,r,info):
            books[key]=r
            report=account_metrics(db,r)
            if period!='since' or plan!='time':report.pop('months')
            emit('mxLedger',period=period,group=label,rule=plan,mode=key,**report,**info)
        main=baskets['reference']
        ref,_=simulate(db,span,top,e,main,'B',rule,out)
        alt=replay(db,Strategy(top),span,TESTS['capped' if plan=='hard' else 'strict'])
        np.testing.assert_allclose(alt.nav,ref.nav,rtol=1.e-10,atol=.001)
        push('base',ref,dict(pulls=0,amount=0.))
        push('empty',*reserve(db,span,top,e,main,rule,out,False))
        for key,bids in baskets.items():
            r,more=reserve(db,span,top,e,bids,rule,out)
            push(key,r,more)
            if plan=='time' and key in ('reference','addWeek','join','addImage','split'):
                if period in ('test','since'):
                    for d in removal(db,e,rank,top,selections[key],span,r,rule,out):
                        emit('mxOmit',period=period,group=label,mode=key,**d)
                emit('mxLeave',period=period,group=label,mode=key,
                     **calendar_stress(db,r,ref))
                free,w=simulate(db,span,top,e,bids,'last',rule,out)
                push(key+'Free',free,dict(checked=w['checked'],amount=w['pullMoney']*1.e6,
                                         targets=w['pullWon'],pulls=w['pulls']))
        if plan=='time':
            keys=['base','empty','core','reference','addWeek','join','addImage','split']
            pairs=[(k,b) for b in ('base','reference') for k in keys[1:] if k!=b]
            contrast({k:books[k] for k in keys},pairs,period,label)


def study(db):
    tr=leadership(db)
    pat=retests(db,tr,inverse(db))
    out,f,up=bank(db,tr,pat)
    core=wide(db,pat,out,f,up)
    e=pat.e.subset(core)
    select={'core':np.ones(len(e),bool),**{k:v.pick[core] for k,v in f.items()}}
    top=prepare(db)
    for label,orders in [('lowPlus',low_atr(db,top)),('BPlus',top)]:
        for pr,years in SPANS.items():
            corebooks(db,orders,e,pat.rank[core],select,pr,db.span(*years),label)
