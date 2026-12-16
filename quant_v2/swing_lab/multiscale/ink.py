"""Separate up/down labels from volume magnitude and test close smoothing."""
import numpy as np
from ..evaluate import emit
from ..pullback.walk import labels
from ..lead.signals import leadership
from .bars import calendar,bars
from .cup import scan
from .pixels import raster,learn_image
from .resolution import population
from .vision import fit_image
from .walk import FIXED,forecasts,train,SPANS
from .measure import compare,stats
from .recognize import Blocks,BLOCKS,TASKS,result
from .unseen import splitfit
from .universe import frame,prepare,summarise
from .cupvalue import common

MODES=('full','signed','onlyVolume','onlyDirection','plain','line','smooth')


def lines(c,width):
    """Price-only, no sign or quantity. Prefix-normalized running means."""
    n,w=c.shape
    if width<1 or width>w or not (c>0).all():raise ValueError('close')
    v=np.column_stack((np.zeros(n),c.astype(float).cumsum(1)))
    end=np.arange(1,w+1)
    start=np.maximum(end-width,0)
    z=(v[:,end]-v[:,start])/(end-start)
    hi,lo=z.max(1,keepdims=True),z.min(1,keepdims=True)
    y=np.clip(np.floor(.50000001+31*np.log(hi/z)/np.maximum(1.e-8,np.log(hi/lo))),0,31)
    prev=np.column_stack([y[:,0],y[:,:-1]])
    a,b=np.minimum(y,prev),np.maximum(y,prev)
    row=np.arange(32)[None,:,None]
    r=np.zeros((n,40,w,2),'i1')
    r[:,:32,:,0]=np.where((a[:,None]<=row)&(row<=b[:,None]),3,0)
    return r


def channel(x,base,mode):
    if mode=='full':return base
    if mode in ('line','smooth'):return lines(x[:,:,1],1 if mode=='line' else 5)
    image=base.copy()
    if mode in ('signed','onlyVolume'):
        image[:,:32]=0
        if mode=='onlyVolume':image[:,:,:,1]=0
    elif mode=='onlyDirection':
        image.fill(0)
        image[:,32:,:,0]=2
        image[:,32:,:,1]=2*np.sign(x[:,:,1]-x[:,:,0])[:,None,:].astype('i1')
    elif mode=='plain':
        image[:,:,:,1]=0
    else:raise ValueError('unknown mask')
    return image


def chunks(db,cal,e,fr):
    x=bars(db,cal,e.ix,40,fr)[0]
    im=np.empty((len(e),40,40,2),'i1')
    for i in range(0,len(e),1024):im[i:i+1024]=raster(x[i:i+1024])
    for k in MODES:
        yield k,channel(x,im,k)


def retest(db,cal):
    e=population(db,'retest')[0]
    out,y=labels(db,e,FIXED)
    raw={k:fit_image(db,e,out,y,img,'tap_'+k) for k,img in chunks(db,cal,e,'daily')}
    preds=forecasts(db,e,out.fill,y,raw)
    for pr,years in SPANS.items():
        a,b=span=db.span(*years)
        ok=out.fill&(e.t>=a)&(e.t+10<=b)
        for item in compare(e.t[ok],out.hit[ok],{k:z.p[ok] for k,z in preds.items()},span,'full'):
            emit('mxInkPair',period=pr,control='full',**item)
        for k,z in preds.items():
            emit('mxInkTrade',period=pr,mode=k,**stats(e,out,z.pick,span))


def shape(db,tr,cal):
    c=scan(db,tr.valid,cal,fridays=True)
    e,m=c.e,c.mask
    y=np.column_stack([m[k] for k in ('strict','round','loose','dry')]).astype('f4')
    for k,z in chunks(db,cal,e,'friday'):
        pred,above,raw=splitfit(db,e,y,z,'held_'+k)
        for p,years in TASKS.items():
            a,b=db.span(*years)
            ok=(e.t>=a)&(e.t<=b)
            emit('mxInkShape',period=p,mode=k,**result(m['strict'][ok],pred[ok],above[ok]))


def last(db,tr,cal):
    e=frame(db,tr)
    paths,eligible,y=prepare(db,e)
    table={}
    for k,z in chunks(db,cal,e,'daily'):
        raw=train(Blocks(db),e,eligible,y,z,'market_'+k,lag=60,years=BLOCKS,
                  sample=lambda ix,yr:common(ix,yr,30000),kinds=('image',),learner=learn_image)
        table['day' if k=='full' else k]=raw.mean((1,2))
    # Keep summarise's day reference name for the complete daily picture in this job.
    for p,years in SPANS.items():
        summarise(db,e,table,y,paths,p,db.span(*years),0)


def study(db):
    cal=calendar(db.dates)
    retest(db,cal)
    tr=leadership(db)
    shape(db,tr,cal)
    last(db,tr,cal)
