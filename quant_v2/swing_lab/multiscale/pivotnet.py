"""Conditional +15/-7 outcome and soft-return forecasts made before the breakout."""
import numpy as np
from ..evaluate import emit
from ..lead.signals import leadership
from ..lead.tickets import paths
from ..lead.trigger import book
from ..pullback.book import instructions
from ..pullback.metrics import auc
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.book import TESTS,Strategy,replay
from .slowpivot import SLOW,HARD
from .cup import scan,take
from .cuptrades import trigger
from .bars import calendar,sequence
from .cupvalue import static
from .measure import assessment,stats,offer_comparison
from .pixels import pictures,learn_image
from .recognize import BLOCKS,Blocks
from .walk import train,forecasts,SPANS
from .bqueue import contrast,account_metrics


def targets(out):
    net=np.nan_to_num(out.net)
    return np.column_stack([out.hit,net<=-.06,net>0,.50+np.clip(net,-.30,.30)/.60]).astype('f4')


def fitted(db,cal,c,out):
    e=c.e
    y=targets(out)
    r,g=static(db,c)
    x=np.column_stack([r,g,db.z[e.ix],db.breadth[e.t]])
    tab=Blocks(db)
    def fit(k,seq=None,**opt):
        return train(tab,e,out.fill,y,seq,k,lag=24,years=BLOCKS,**opt).mean((1,2))
    raw={'geometry':fit('geometry',x=g,kinds=('linear',)),'tab':fit('tab',x=x,kinds=('linear',))}
    for tag,key,w in [('day','daily',208),('week','partial',40)]:
        z=sequence(db,cal,e.ix,key)
        raw[tag]=fit(tag,z)
        if tag=='week':
            raw['joint']=fit('joint',np.concatenate([sequence(db,cal,e.ix,'daily'),z],2),x=x)
        raw[tag+'Image']=fit(tag+'Image',pictures(db,cal,e.ix,key,w),
                             kinds=('image',),learner=learn_image)
    raw['blend']=(raw['day']+raw['week'])/2.
    raw['images']=(raw['dayImage']+raw['weekImage'])/2.
    raw['multi']=(raw['joint']+raw['images']+raw['blend'])/3.
    f=forecasts(db,e,out.fill,y,{k:v[:,0] for k,v in raw.items()},24)
    # For a continuous head the link is a proxy only. Report the raw rank
    # and score using the past distribution before a fill, never a probability.
    from .walk import Score
    scores={}
    for k,v in raw.items():
        z=v[:,3]
        take=np.zeros(len(z),bool)
        for year in range(2020,2027):
            a,b=db.span(year,year)
            history=(e.t+24<a)&np.isfinite(z)
            current=(e.t>=a)&(e.t<=b)
            assert history.sum()>=50
            take[current]=z[current]>=np.quantile(z[history],.90)
        scores[k]=Score(z,.60*(z-.5),take)
    return f,scores


def evaluate(db,c,out,costly,bank):
    e=c.e
    groups={'all':c.mask['all'],'strict':c.mask['strict']}
    assessment(db,e,out,bank['hit'],base='tab',lag=24,groups=groups,yearly=False)
    for label,T in bank.items():
        offer_comparison(db,e,out,{'any':c.mask['all'],**{k:v.pick for k,v in T.items()}},
                         'any',lag=24,group=label)
        for p,years in SPANS.items():
            a,b=span=db.span(*years)
            for g,flag in groups.items():
                use=out.fill&(e.t>=a)&(e.t+24<=b)&flag
                for key,z in [('any',None),*T.items()]:
                    if key=='any' and label=='ev':continue
                    picked=flag if z is None else z.pick&flag
                    v=use&picked
                    rec=stats(e,out,picked,span,24,ci=g=='all')
                    r=stats(e,costly,picked,span,24,ci=False)
                    extra={}
                    if z is not None and use.sum()>=20:
                        y=out.net[use]
                        extra['direction']=auc(y>0,z.raw[use])
                        extra['correlation']=np.corrcoef(y,z.raw[use])[0,1]
                        if v.sum()>=10:extra['forecast']=100*z.p[v].mean()
                        if label=='ev':
                            pred=z.p[use]
                            extra['rmse']=np.sqrt(np.mean((pred-y)**2))*100
                            extra['bias']=(pred-y).mean()*100
                    emit('mxConditional',mode=key,head=label,period=p,group=g,
                         **rec,hard=r.get('ev'),hardN=r['n'],**extra)


def accounts(db,tr,c,li,bank,sims):
    e=c.e
    top=low_atr(db,prepare(db))
    blank=[[] for _ in top]
    bids={'strict':instructions(db,e,c.mask['strict'],tr.score[e.ix])}
    for tag,T in bank.items():
        for k in ('geometry','tab','blend','images','joint','multi'):
            bids[tag+'_'+k]=instructions(db,e,T[k].pick,T[k].raw)
    for p,years in SPANS.items():
        span=db.span(*years)
        for mode,r,test in [('base',SLOW,'strict'),('hard',HARD,'capped')]:
            z,detail=sims[mode]
            ref=replay(db,Strategy(top),span,TESTS[test])
            results={'base':ref}
            emit('mxLedger',group='combined',mode='base',rule=mode,period=p,
                 **account_metrics(db,ref))
            for key,b in bids.items():
                for group,orders in [('combined',top),('solo',blank)]:
                    alt,info=book(db,span,orders,e,li,b,r,z,detail)
                    m=account_metrics(db,alt)
                    if p!='since' or mode!='base':m.pop('months')
                    emit('mxLedger',group=group,mode=key,rule=mode,period=p,**m,**info)
                    if group=='combined':results[key]=alt
            if mode=='base':
                contrast(results,[(k,'base') for k in results if k!='base'],p,'combined')


def study(db):
    cal=calendar(db.dates)
    tr=leadership(db)
    c=take(scan(db,tr.valid,cal))
    li=trigger(db,c)
    sims={k:paths(db,c.e,li,r,c.mask['all']) for k,r in [('base',SLOW),('hard',HARD)]}
    z=sims['base'][0]
    f,ev=fitted(db,cal,c,z)
    bank={'hit':f,'ev':ev}
    evaluate(db,c,z,sims['hard'][0],bank)
    accounts(db,tr,c,li,bank,sims)
