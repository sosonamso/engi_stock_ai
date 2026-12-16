"""Controlled time and stop changes for supply, contractions and pullbacks."""
from dataclasses import replace
import numpy as np
from ..data import C,L,H
from ..lead.signals import retests,inverse,coils
from .cup import strict
from .setups import activity
from .features import features
from .orders import Bid,execute
from .outcome import FAST,SLOW,play
from .ledger import feed,compare
from .statistics import audit


def families(db,f):
    cup,tr=strict(db)
    yield 'cup',cup.e.ix,cup.e.peak
    for label,setup in [('coil',coils(db,tr)),('retest',retests(db,tr,inverse(db)))]:
        take=setup.masks['quiet']
        ix=setup.e.ix[take]
        pivot=setup.pivot[take] if label=='coil' else setup.e.peak[take]
        yield label,ix,pivot
    a,b,c=activity(db,f)
    for tag,mask in [('pax',a|b),('vcp',f.vcp),('coiled',f.coiled),('qBreak',f.qBreak),
                     ('high',f.highClose),('grail',f.grail),('avwap',c),('second',f.second),
                     ('stockbee',f.stockbee),('ep10',f.ep10),('pocket',f.pivotMA)]:
        ix=np.flatnonzero(f.only&mask)
        yield tag,ix,None


def structural(db,x):
    p=db.tape[db.lut[x.t[:,None]+np.arange(-4,1),x.sid[:,None]],L].min(1)*.997
    stopLine=x.ratio*p
    planned=np.clip(1-stopLine/x.cap,.02,.07)
    # Pre-commit using the limit, not the later execution. Quantity cannot
    # increase even if the session subsequently gives a cheaper fill.
    live=np.clip(1.-stopLine/np.where(x.fill,x.raw,x.cap),.02,.07)
    assert (live<=planned+1.e-8).all()
    allocation=np.minimum(.1,.004/planned)
    return live,allocation


def family(db,name,ix,pivot):
    style='rim' if pivot is not None else 'high'
    main=Bid(style)
    cases={'open':execute(db,ix,Bid('open')),'trigger':execute(db,ix,main,pivot),
           'one':execute(db,ix,Bid('plus1')),'two':execute(db,ix,Bid('plus2')),
           'halfATR':execute(db,ix,Bid('halfATR'))}
    if pivot is not None:cases['high']=execute(db,ix,Bid('high'))
    for tag,r in [('slow',SLOW),('fast',FAST)]:
        outcomes={k:play(db,x,r) for k,x in cases.items()}
        audit(db,outcomes,('hist','test','follow','all'),'shape',name,
              ci=tag=='slow',rule=tag,brief=True)
    x=cases['trigger']
    risk,cap=structural(db,x)
    hard=execute(db,ix,replace(main,cross=.002,slip=.002),pivot)
    hardRisk,_=structural(db,hard)
    terms=replace(FAST,through=.002,slip=.002,stop_extra=.002,haircut=1.)
    out=dict(fast=play(db,x,FAST),lateLow=play(db,x,replace(FAST,path='lowFirst')),
             fastClose=play(db,x,replace(FAST,path='close')),
             slow=play(db,x,SLOW),slowClose=play(db,x,replace(SLOW,path='close')),
             structure=play(db,x,FAST,risk,2*risk),
             wait=play(db,x,replace(FAST,path='close'),risk,2*risk),
             time=play(db,x,replace(FAST,gain=10.,risk=1.)),
             hard=play(db,hard,terms,hardRisk,2*hardRisk))
    audit(db,out,('hist','test','all'),'structure',name,control='fast',ci=False,brief=True)
    if name in ('cup','coil','retest','pax','coiled','vcp','second','avwap'):
        def submit(v,bound=.1):return [feed(db,v,sort=-db.x[ix,44],cap=bound)]
        book={k:submit(v) for k,v in out.items()}
        book['size']=submit(out['structure'],cap)
        book['sizeClose']=submit(out['wait'],cap)
        book['sizeHard']=submit(out['hard'],cap)
        book['riskSlow']=submit(out['slow'],.004/.07)
        book['one']=submit(play(db,cases['one'],SLOW))
        book['open']=submit(play(db,cases['open'],SLOW))
        compare(db,book,('hist','test','all'),'shape',group=name,ci=False)


def study(db):
    f=features(db)
    for name,ix,pivot in families(db,f):
        if len(ix)>10:family(db,name,ix,pivot)
