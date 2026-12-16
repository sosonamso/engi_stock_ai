"""Oversold breadth. No optimized number of signals or ex-post exclusions."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..data import C
from ..rebuild.validation import circular_sum
from .features import features
from .orders import Bid,execute
from .outcome import Exit,play
from .community import ATOPEN,REFERENCE
from .statistics import stats,period,audit
from .ledger import feed,compare


PERIODS=('hist','follow','test','old','prior','all')
REC=replace(REFERENCE,hold=10,recovery='ma5')
NORMAL=Exit(hold=10,gain=10.,risk=1.,recovery='ma5')
FIXED3=replace(NORMAL,hold=3,recovery='')
HARD=replace(NORMAL,slip=.002,stop_extra=.002,haircut=1.)


def market(db,f,flag):
    total=np.bincount(db.t[f.active],minlength=db.days)
    members=np.bincount(db.t[f.active&flag],minlength=db.days)
    share=members/np.maximum(1,total)
    other=np.maximum(0,members-1)/np.maximum(1,total-1)
    # Prior distribution includes non-signal days. The floor stops tiny regimes.
    tail=np.full(db.days,np.inf)
    for t in range(252,db.days):
        prev=share[t-252:t]
        if (total[t-252:t]>=20).sum()>=230:
            tail[t]=max(.02,np.quantile(prev,.90))
    top=share>=tail
    return SimpleNamespace(n=total,k=members,rate=share,other=other,top=top,
            shock=share>=.05,lower=share<.02,upper=share>=.10,mid=(share>=.02)&(share<.05),
            band=np.digitize(share,[.02,.05,.1]),count=np.digitize(members,[11,21,51]))


def unique(y,valid):
    # Enter at most once per name. Do not use a sale to order that morning.
    last={}
    out=np.zeros(len(valid),bool)
    for i in np.flatnonzero(valid&y.fill):
        k=y.start.sid[i]
        if y.t[i]>=last.get(k,-1):
            out[i]=True
            last[k]=y.end[i]
    return out


def detail(db,y,span,mask):
    valid=mask&y.fill
    a,b=span
    if valid.sum()<10:return dict(n=valid.sum())
    t=y.t[valid]
    amt=y.net[valid]*100
    q=stats(y,mask)
    days=np.zeros((b-a+1,2))
    np.add.at(days,t-a,np.column_stack((amt,np.ones(len(t)))))
    q['clusters']=np.sum(np.diff(np.r_[False,days[:,1]>0].astype(int))>0)
    # Diagnostic only. Exclude the largest POSITIVE profit clusters.
    for length,name in [(1,'days'),(20,'months')]:
        blocked=np.add.reduceat(days,np.arange(0,len(days),length),axis=0)
        ordered=blocked[np.argsort(blocked[:,0])[::-1]]
        for n in (1,3,5):
            rem=ordered[n:].sum(0)
            if rem[1]>=10:q['no'+name+str(n)]=rem[0]/rem[1]
    for length in (20,60):
        sim=circular_sum(days,length,3000,2117+length)
        k=sim[:,1]>0
        if k.mean()>.95:q['interval'+str(length)]=np.percentile(sim[k,0]/sim[k,1],[2.5,97.5])
    return q


def splits(db,y,v,tag):
    masks={'all':np.ones(db.days,bool),'over5':v.shock,'over10':v.upper,'prior90':v.top,
           'others5':v.other>=.05,'riskOn':db.allowed,'riskOff':~db.allowed,
           'on5':v.shock&db.allowed,'off5':v.shock&~db.allowed}
    masks.update({'count'+str(j):v.count==j for j in range(4)})
    masks.update({'ratio'+str(j):v.band==j for j in range(4)})
    for p in PERIODS:
        a,b=span=period(db,p)
        mature=(y.t>=a)&(y.t+10<=b)
        for k,day in masks.items():
            mask=day[y.t]&mature
            if p in ('old','prior','all') and k.startswith('count'):continue
            emit('rsBreadth',rule=tag,period=p,group=k,
                 **detail(db,y,span,mask))
        emit('rsBreadth',rule=tag,period=p,group='noOverlap',
             **detail(db,y,span,unique(y,mature)))


def tests(db,ix,tag):
    x=execute(db,ix,ATOPEN)
    orig=play(db,x,REC)
    same={'ma5':orig,'d3':play(db,x,REFERENCE),
          'o5':play(db,x,replace(REFERENCE,hold=5,final='open')),
          'd5':play(db,x,replace(REFERENCE,hold=5)),
          'd10':play(db,x,replace(REFERENCE,hold=10)),
          'ma5At5':play(db,x,replace(REC,hold=5)),
          'ma5Stop':play(db,x,replace(REC,risk=.07)),
          'ma5Cost':play(db,x,replace(REC,flat=.008))}
    audit(db,same,PERIODS,'rsiExit',group=tag,control='d3')
    del same
    return orig


def mainbook(db,ix,f,m,tag,y):
    sort=-f.value[ix]
    t=db.t[ix]
    def book(x,where=None,**kw):
        return [feed(db,x,mask=None if where is None else where[t],sort=sort,**kw)]
    ref=book(y,flat=.004)
    compare(db,{'auction':ref},PERIODS,'rsiDiagnostic',group=tag,ci=False,auction_sizing=True,participation=0.)
    opened=execute(db,ix,Bid('open'))
    z=play(db,opened,NORMAL)
    daily={'open':z,'three':play(db,opened,FIXED3),'stop':play(db,opened,replace(NORMAL,risk=.07)),
           'high':play(db,execute(db,ix,Bid('high')),NORMAL),
           'plus1':play(db,execute(db,ix,Bid('plus1')),NORMAL),
           'halfATR':play(db,execute(db,ix,Bid('halfATR')),NORMAL),
           'hard':play(db,execute(db,ix,Bid('open',slip=.002)),HARD)}
    audit(db,daily,('hist','follow','test','all'),'rsiEntry',group=tag)
    for k,filter_ in (('over5',m.shock),('prior90',m.top)):
        audit(db,daily,('hist','test','all'),'rsiCrisis',group=tag,stage=k,mask=filter_[t])
    cases={k:book(v) for k,v in daily.items()}
    cases.update(reserved=ref,prior90=book(z,m.top),over5=book(z,m.shock),over10=book(z,m.upper),
                 over5Stop=book(daily['stop'],m.shock),over5Hard=book(daily['hard'],m.shock),
                 over5High=book(daily['high'],m.shock),under2=book(z,m.lower),
                 median=[feed(db,z,sort=-f.turn[ix])],
                 lowVol=[feed(db,z,sort=db.x[ix,32])],
                 limited=book(z,m.shock,daily=3))
    compare(db,cases,PERIODS,'rsi',group=tag,curve=('open','prior90','over5','over10','high','lowVol'))


def study(db):
    f=features(db)
    for tag,flag in (('rsi5',f.rsi5),('rsi10',f.rsi10)):
        ix=np.flatnonzero(f.only&flag)
        y=tests(db,ix,tag)
        v=market(db,f,flag)
        splits(db,y,v,tag)
        mainbook(db,ix,f,v,tag,y)
