"""Compare price-only standing instructions and volume-confirmed second days."""
from dataclasses import replace
import numpy as np
from ..data import O,C,H,L,RAW,VOL,SEG
from ..evaluate import emit
from ..rebuild.validation import circular_sum
from .features import features
from .community import ATOPEN,REFERENCE
from .orders import Bid,execute
from .outcome import play,Exit,FAST,SLOW
from .statistics import audit,stats,period
from .ledger import feed,compare

HIST=('hist','follow','old','prior','test','all')
DAILY=Exit(hold=3,risk=1.,gain=10.)
COST=replace(FAST,slip=.002,haircut=1.,through=.002,stop_extra=.002)


def atr_mask(db,f,board=True):
    """Same number of candidates at the same decision date and exchange."""
    alt=np.zeros(db.n,bool)
    for t in range(db.days):
        r=db.sl(t)
        idx=np.flatnonzero(f.only[r]&f.volUp[r])+r.start
        for m in ([0,1] if board else [-1]):
            eligible=idx[f.board[idx]==m] if m!=-1 else idx
            n=f.stockbee[eligible].sum()
            if n:
                winners=eligible[np.argsort(-f.atrMove[eligible],kind='stable')[:n]]
                alt[winners]=True
    assert alt.sum()==(f.only&f.stockbee).sum()
    return alt


def match(db,f,alt):
    original=f.only&f.stockbee
    ix=np.flatnonzero(original|alt)
    x=execute(db,ix,ATOPEN)
    n=original[ix].astype(float)
    m=alt[ix].astype(float)
    for h in (1,3,5,10):
        y=play(db,x,replace(REFERENCE,hold=h))
        for p in HIST:
            a,b=period(db,p)
            use=(x.t>=a)&(x.t+h<=b)
            assert n[use].sum()==m[use].sum()
            daily=np.zeros((b+1-a,3))
            np.add.at(daily,x.t[use]-a,np.column_stack((n[use],n[use]*y.net[use]*100,m[use]*y.net[use]*100)))
            k,normal,atr=daily.sum(0)
            if k<10:continue
            intervals={}
            for block in (20,60):
                sim=circular_sum(daily,block,4000,4555+h+block)
                valid=sim[:,0]>0
                intervals['ci'+str(block)]=np.percentile((sim[valid,2]-sim[valid,1])/sim[valid,0],[2.5,97.5])
            emit('rsAtr',period=p,h=h,n=k,same=(use&(m==1)&(n==1)).sum(),normal=normal/k,
                 atr=atr/k,delta=(atr-normal)/k,**intervals)


def diagnostics(db,ix,x,y):
    # These columns describe the *future* of an instruction. Never a filter.
    prior=db.tape[db.lut[x.t,x.sid]]
    nextbar=db.tape[db.lut[np.minimum(x.t+1,db.days-1),x.sid]]
    v0=np.rint(prior[:,VOL]*prior[:,O]/prior[:,RAW])
    v1=np.rint(nextbar[:,VOL]*nextbar[:,O]/np.maximum(nextbar[:,RAW],1.))
    price=nextbar[:,C]>=prior[:,C]*1.04-1.e-8
    possible=(v1>v0)&(v1>100000)
    for p in HIST:
        a,b=period(db,p)
        active=(x.t>=a)&(x.t+3<=b)&x.fill
        for k,event in [('all',active),('possible',active&possible),('impossible',active&~possible),
                        ('confirmed',active&price&possible),('faded',active&~price),
                        ('opening',active&x.atgap),('late',active&x.late)]:
            if event.sum()<10:continue
            v=y.net[event]*100
            emit('rsFuture',period=p,group=k,n=event.sum(),ev=v.mean(),win=100*(v>0).mean(),
                 close=100*(nextbar[event,C]/x.basis[event]-1.).mean())


def early(db,f):
    """T decision, T+1 price crossing. T+1 volume and close strictly forbidden."""
    ix=np.flatnonzero(f.only)
    keep={}
    for mode,bid in [('plus4',Bid('plus4')),('atr15',Bid('atr15')),('wideATR',Bid('atr15',ceiling=.15)),
                     ('plus1',Bid('plus1')),('high',Bid('high')),('open',Bid('open'))]:
        x=execute(db,ix,bid)
        for label,r in [('three',DAILY),('fast',FAST)]:
            y=play(db,x,r)
            if mode=='plus4' and label=='three':diagnostics(db,ix,x,y)
            for p in HIST:
                a,b=period(db,p)
                valid=(x.t>=a)&(x.t+r.hold<=b)
                info=stats(y,valid,brief=True)
                emit('rsEarly',period=p,mode=mode,rule=label,**info)
            if label=='fast':
                keep[mode]=[feed(db,y,sort=-f.turn[ix])]
        del y,x
    compare(db,keep,('hist','test','all','follow'),'first',curve=('plus4','atr15'))
    del keep


def later(db,f,alt):
    setups=dict(stockbee=f.stockbee,upper=f.stockbee&f.upper,atr15=f.atr15,sameATR=alt,ep10=f.ep10,
                epATR=f.epATR,second=f.second,first=f.volUp&f.upper&f.quiet)
    for group,flag in setups.items():
        ix=np.flatnonzero(f.only&flag)
        orders={k:execute(db,ix,Bid(k)) for k in ('open','high','plus1','plus4','halfATR')}
        for label,r in [('three',DAILY),('fast',FAST),('slow',SLOW)]:
            out={k:play(db,x,r) for k,x in orders.items()}
            audit(db,out,('hist','test','follow','all'),'second',group=group,rule=label,
                  ci=label=='fast',brief=label!='fast')
            if label=='fast':
                out['hard']=play(db,execute(db,ix,Bid('high',cross=.002,slip=.002)),COST)
                cases={k:[feed(db,v,sort=-f.value[ix])] for k,v in out.items()}
                compare(db,cases,('hist','test','all'),'second',group=group,ci=False)


def study(db):
    f=features(db)
    alt=atr_mask(db,f)
    match(db,f,alt)
    later(db,f,alt)
    early(db,f)
