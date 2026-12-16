"""Frozen geometrical detector as the only gate *before* a conditional pivot order."""
import numpy as np
from ..evaluate import emit
from ..lead.signals import leadership,dedup
from ..lead.trigger import book
from ..lead.tickets import paths
from ..pullback.book import instructions
from ..pullback.outcomes import play
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.book import replay,Strategy,TESTS
from .bars import calendar
from .cup import scan
from .cuptrades import trigger
from .measure import stats
from .bqueue import account_metrics,contrast
from .recognize import Blocks,BLOCKS,TASKS,balanced,result
from .walk import train,forecasts,FIXED
from .pixels import pictures,learn_image,scramble
from .slowpivot import FAST,SLOW,HARD


def detector(db,cal,c):
    e=c.e
    m=c.mask
    y=np.column_stack([m[k] for k in ('strict','round','loose','dry')]).astype('f4')
    active=np.ones(len(e),bool)
    panel=Blocks(db)
    raw={}
    for k,h,w in [('full','daily',208),('scramble','daily',208),('weekly','friday',40)]:
        img=pictures(db,cal,e.ix,h,w)
        if k=='scramble':img=scramble(img)
        raw[k]=train(panel,e,active,y,img,k,lag=0,years=BLOCKS,kinds=('image',),
                     learner=learn_image,sample=lambda t,yr:balanced(t,yr,m['strict']))
        del img
    raw['combo']=(raw['weekly']+raw['full'])/2
    f=forecasts(panel,e,active,y,raw,lag=0,years=BLOCKS)
    for period,yr in TASKS.items():
        a,b=db.span(*yr)
        ix=(e.t>=a)&(e.t<=b)
        for k,v in f.items():
            emit('mxReplicaShape',period=period,mode=k,**result(m['strict'][ix],v.p[ix],v.pick[ix]))
    return f


def check(db,tr,c,sels):
    li=trigger(db,c)
    e=c.e
    rules={'fast':FAST,'slow':SLOW,'hard':HARD}
    out={k:paths(db,e,li,r,c.mask['all']) for k,r in rules.items()}
    opening=play(db,e,FIXED)
    for p,yr in TASKS.items():
        a,b=span=db.span(*yr)
        for k,sel in sels.items():
            for key,(res,meta) in [('open',(opening,{})),*out.items()]:
                lag=10 if key=='open' else rules[key].maturity
                emit('mxDetector',period=p,mode=k,rule=key,**stats(e,res,sel,span,lag,ci=key=='slow'))
    low=low_atr(db,prepare(db))
    blank=[[] for _ in low]
    rank=tr.score[e.ix]
    bids={k:instructions(db,e,q,rank) for k,q in sels.items() if k in
          ('rule','weekly','full','scramble','both','either','combo')}
    for p,yr in TASKS.items():
        span=db.span(*yr)
        for key in ('slow','hard'):
            r=rules[key]
            test=TESTS['strict' if key=='slow' else 'capped']
            results={'base':replay(db,Strategy(low),span,test)}
            emit('mxLedger',group='low',period=p,mode='base',rule=key,**account_metrics(db,results['base']))
            for group,top in [('low',low),('solo',blank)]:
                for name,orders in bids.items():
                    z,info=book(db,span,top,e,li,orders,r,*out[key])
                    m=account_metrics(db,z)
                    if p!='since' or key=='hard':m.pop('months')
                    emit('mxLedger',group=group,period=p,mode=name,rule=key,**info,**m)
                    if group=='low':results[name]=z
            if key=='slow':
                contrast(results,[(k,'base') for k in results if k!='base'],p,'low')


def study(db):
    tr=leadership(db)
    cal=calendar(db.dates)
    raw=scan(db,tr.valid,cal,fridays=True)
    f=detector(db,cal,raw)
    j=dedup(raw.e.sid,raw.e.t)
    c=raw.cut(j)
    sel={k:v.pick[j] for k,v in f.items()}
    a,b=c.mask['strict'],sel['weekly']
    sel.update(rule=a,all=c.mask['all'],both=a&b,either=a|b,added=b&~a,missed=a&~b,
               quiet=b&c.mask['dry'],trend=b&tr.trend[c.e.ix])
    check(db,tr,c,sel)
