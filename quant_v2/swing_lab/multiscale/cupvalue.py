"""Direct prediction of trade outcomes on unfiltered handle/closing-high frames."""
import numpy as np
from ..evaluate import emit
from ..lead.signals import leadership
from ..pullback.walk import labels
from .cup import scan,take
from .walk import train,forecasts,FIXED,SPANS
from .recognize import Blocks,BLOCKS
from .resolution import descendants
from .measure import assessment,choices,offer_comparison,compare
from .pixels import pictures,scramble,learn_image
from .bars import calendar,sequence


def common(tr,yr,limit=20000):
    if len(tr)<=limit:return tr
    return np.sort(np.random.default_rng(13953+yr).choice(tr,limit,replace=False))


def static(db,frame):
    a=frame.e.ix
    m=frame.geometry
    risk=db.x[a][:,[0,1,2,3,4,20,21,30,32,40,41]]
    geom=np.column_stack([m[k] for k in ('width','right','depth','handle','recovery','close',
                                        'location','floor','prior','relative')]+
                          [frame.mask[k] for k in ('strict','round','loose','quiet','burst')])
    return risk,geom


def run(db,confirm):
    cal=calendar(db.dates)
    frame=take(scan(db,leadership(db).valid,cal,confirm=confirm))
    e=frame.e
    out,y=labels(db,e,FIXED)
    panel=Blocks(db)
    risk,g=static(db,frame)
    def fit(key,seq,kind='image',features=None):
        return train(panel,e,out.fill,y,seq,key,x=features,lag=10,years=BLOCKS,kinds=(kind,),
                     learner=learn_image if kind=='image' else None,sample=common)
    raw=dict(risk=fit('risk',None,'linear',risk),geometry=fit('geometry',None,'linear',g))
    raw['sequence']=fit('sequence',sequence(db,cal,e.ix,'daily',208),'cnn')
    for k,h,w in [('full','daily',208),('scramble','daily',208),('short','daily',40),('weekly','partial',40)]:
        x=pictures(db,cal,e.ix,h,w)
        if k=='scramble':x=scramble(x)
        raw[k]=fit(k,x)
        del x
    raw['combo']=(raw['full']+raw['weekly'])*.5
    raw['context']=(raw['combo']*.5+(raw['risk']+raw['geometry'])*.25)
    f=forecasts(db,e,out.fill,y,raw)
    groups={'all':frame.mask['all'],'strict':frame.mask['strict']}
    assessment(db,e,out,f,base='scramble',groups=groups)
    choices(db,e,out,f,groups)
    for k,m in groups.items():
        offer_comparison(db,e,out,{'any':m,**{name:m&v.pick for name,v in f.items()}},'any',group=k)
    descendants(db,e,out,y,raw,'direct')
    for p,years in SPANS.items():
        a,b=span=db.span(*years)
        q=out.fill&(e.t>=a)&(e.t+10<=b)
        for base,tags in [('full',('full','weekly','short','combo','sequence','scramble')),
                          ('risk',('risk','geometry','combo','context'))]:
            for diff in compare(e.t[q],out.hit[q],{k:f[k].p[q] for k in tags},span,base):
                emit('mxPicturePair',period=p,control=base,**diff)


def study(db):
    run(db,False)
