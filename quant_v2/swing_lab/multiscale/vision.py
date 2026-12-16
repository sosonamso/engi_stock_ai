"""Does a true two-dimensional price-volume chart predict the same trades?"""
import numpy as np
from ..pullback.walk import labels
from ..lead.counter import FIXED
from ..evaluate import emit
from .walk import train,forecasts,SPANS
from .bars import calendar,sequence
from .pixels import pictures,learn_image,scramble
from .resolution import population,descendants
from .measure import choices,assessment,offer_comparison,compare


def fit_image(db,e,out,y,im,mode,**options):
    return train(db,e,out.fill,y,im,mode,kinds=('image',),learner=learn_image,**options)


def compare_images(db,e,out,y,raw,groups,base,primary):
    f=forecasts(db,e,out.fill,y,raw,trace=raw.keys())
    assessment(db,e,out,f,primary=primary,groups=groups,base=base,direct=True)
    choices(db,e,out,f,groups)
    for g,m in groups.items():
        offer_comparison(db,e,out,{k:v.pick&m for k,v in f.items()},base,group=g)
    descendants(db,e,out,y,raw,'image')
    return f


def study(db):
    e,_,_,groups=population(db,'retest')
    cal=calendar(db.dates)
    out,y=labels(db,e,FIXED)
    raw={}
    for k,frame in [('day','daily'),('week','week')]:
        x=pictures(db,cal,e.ix,frame,40)
        raw[k]=fit_image(db,e,out,y,x,k)
        raw[k+'Shuffled']=fit_image(db,e,out,y,scramble(x),k+'Shuffled')
        del x
        raw[k+'Path']=train(db,e,out.fill,y,sequence(db,cal,e.ix,frame),k+'Path')
    raw['blend']=(raw['day']+raw['week'])*.5
    raw['blendPath']=(raw['dayPath']+raw['weekPath'])*.5
    raw['multi']=(raw['blend'].mean((1,2))[:,0]+raw['blendPath'].mean((1,2))[:,0])*.5
    f=compare_images(db,e,out,y,raw,groups,'dayPath',('dayPath','day','week','blend','multi'))
    for period,years in SPANS.items():
        a,b=span=db.span(*years)
        ix=out.fill&(e.t>=a)&(e.t+10<=b)
        for key in ('day','week','blend'):
            tags=[key,key+'Path']
            if key!='blend':tags.append(key+'Shuffled')
            for v in compare(e.t[ix],out.hit[ix],{k:f[k].p[ix] for k in tags},span,key):
                emit('mxPicturePair',period=period,control=key,**v)
