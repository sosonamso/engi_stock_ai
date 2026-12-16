"""Real-price rule recognition. A true shape label is not a trade label."""
import numpy as np
from dataclasses import dataclass
from ..evaluate import emit
from ..lead.signals import leadership
from ..pullback.metrics import auc
from ..pullback.outcomes import play
from .bars import calendar,sequence
from .cup import scan
from .walk import train,forecasts,FIXED,HARD,TIME,LONG
from .measure import compare,stats
from .pixels import pictures,scramble,learn_image

BLOCKS={2019:2020,2021:2023,2024:2026}
TASKS=dict(test=(2024,2026),prior=(2021,2023),since=(2021,2026))


class Blocks:
    def __init__(self,db):
        self.db=db
        self.dates=db.dates
    def span(self,first,last):
        if first!=last or first not in BLOCKS:raise ValueError('block')
        return self.db.span(first,BLOCKS[first])


def balanced(tr,year,y,limit=20000):
    plus=tr[y[tr]]
    minus=tr[~y[tr]]
    if not len(plus) or not len(minus):raise ValueError('two classes required')
    rng=np.random.default_rng(2099+year)
    n=min(3*limit//4,len(minus))
    p=min(n//3,max(len(plus),min(len(plus)*20,n//3)))
    pos=np.concatenate([rng.permutation(plus) for _ in range((p+len(plus)-1)//len(plus))])[:p]
    return rng.permutation(np.r_[pos,rng.choice(minus,n,replace=False)])


def average_precision(y,p):
    if not y.sum():return np.nan
    j=np.argsort(-p,kind='stable')
    block=np.r_[p[j][1:]!=p[j][:-1],True]
    count=np.arange(1,1+len(j))[block]
    hits=y[j].cumsum()[block]
    precision=hits/count
    return np.diff(np.r_[0,hits])@precision/hits[-1]


def result(y,p,selection):
    y=np.asarray(y,bool)
    q=y&selection
    return dict(n=len(y),positive=y.sum(),base=y.mean()*100,selected=selection.sum(),found=q.sum(),
                precision=q.sum()/max(selection.sum(),1)*100 if selection.any() else None,
                recall=q.sum()/max(y.sum(),1)*100 if y.any() else None,
                predicted=100*p.mean(),auc=auc(y,p),ap=100*average_precision(y,p),
                brier=np.mean((p-y)**2))


def measure(db,cups,f):
    e=cups.e
    m=cups.mask
    strict=m['strict']
    from ..lead.signals import dedup
    ix=dedup(e.sid,e.t)
    sig=e.subset(ix)
    outputs={tag:play(db,sig,r) for tag,r in [('fixed',FIXED),('time',TIME),('hard',HARD),('long',LONG)]}
    for pr,(a,b) in TASKS.items():
        s,t=span=db.span(a,b)
        mask=(e.t>=s)&(e.t<=t)
        table={k:v.p[mask] for k,v in f.items()}
        for row in compare(e.t[mask],strict[mask],table,span,'scramble'):
            emit('mxShapePair',period=pr,control='scramble',**row)
        for k,v in f.items():
            for group,q in [('all',mask),('round',mask&(strict|m['pointed'])),('prior',mask&m['round'])]:
                if q.sum()<20 or strict[q].sum()<3 or strict[q].all():continue
                emit('mxShape',period=pr,mode=k,group=group,
                     **result(strict[q],v.p[q],v.pick[q]))
        selections={k:v.pick[ix] for k,v in f.items()}
        selections.update(all=np.ones(len(ix),bool),rule=strict[ix])
        for k,sel in selections.items():
            for mode,out in outputs.items():
                lag=20 if mode=='long' else 10
                emit('mxSignal',period=pr,group='shape',mode=k,rule=mode,
                     **stats(sig,out,sel,span,lag,ci=mode=='fixed'))
        for k in ('full','weekly','scramble'):
            choice=f[k].pick[ix]
            for h,q in [('found',choice&strict[ix]),('extra',choice&~strict[ix]),
                        ('miss',~choice&strict[ix]),('other',~choice&~strict[ix])]:
                emit('mxCells',period=pr,mode=k,group=h,
                     **stats(sig,outputs['fixed'],q,span,ci=False))


def study(db):
    cal=calendar(db.dates)
    cups=scan(db,leadership(db).valid,cal,fridays=True)
    e=cups.e
    m=cups.mask
    y=np.column_stack([m[k] for k in ('strict','round','loose','dry')]).astype('f4')
    emit('mxPictures',count=len(e),positive=m['strict'].sum(),dates=len(np.unique(e.t)),
        totals=y.sum(0),friday=(cal.weekday[e.t]==4).sum())
    panel=Blocks(db)
    eligible=np.ones(len(e),bool)
    def sample(tr,yr):
        return balanced(tr,yr,m['strict'])
    def fit(key,seq,kind='image',features=None):
        return train(panel,e,eligible,y,seq,key,x=features,lag=0,years=BLOCKS,kinds=(kind,),
                     learner=learn_image if kind=='image' else None,sample=sample)
    # A weak non-geometric control. Never include label-derived price landmarks.
    risk=db.x[e.ix][:,[0,1,2,3,4,20,21,30,32,40,41]]
    raw=dict(risk=fit('risk',None,'linear',risk))
    raw['sequence']=fit('sequence',sequence(db,cal,e.ix,'daily',208),'cnn')
    for k,h,w in [('full','daily',208),('scramble','daily',208),('short','daily',40),('weekly','friday',40)]:
        img=pictures(db,cal,e.ix,h,w)
        if k=='scramble':img=scramble(img)
        raw[k]=fit(k,img)
        del img
    raw['combo']=(raw['weekly']+raw['full'])/2
    f=forecasts(panel,e,eligible,y,raw,lag=0,years=BLOCKS,trace=raw.keys())
    measure(db,cups,f)
    for k,tensor in raw.items():
        for j in (0,1):
            value=forecasts(panel,e,eligible,y,{k:tensor[:,j:j+1]},lag=0,years=BLOCKS)[k]
            for pr,(a,b) in TASKS.items():
                use=(db.year[e.t]>=a)&(db.year[e.t]<=b)
                emit('mxShapeSeed',period=pr,mode=k,seed=j+1,
                     **result(m['strict'][use],value.p[use],value.pick[use]))
