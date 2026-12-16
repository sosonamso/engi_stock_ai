"""Did one crash make reversion look profitable? Same-day and cash controls."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from .features import features
from .orders import execute,Bid
from .outcome import play
from .breadth import market,detail,NORMAL,REC,ATOPEN
from .statistics import audit,period
from .community import REFERENCE
from .ledger import feed,compare


def cohort(db,ix,v,label,events):
    t=db.t[ix]
    groups=dict(all=np.ones(len(t),bool),regular=v.rate[t]<.05,alarm=v.shock[t],deep=v.upper[t],
                rest=v.shock[t]&~db.allowed[t],panic=v.upper[t]&~db.allowed[t])
    for p in ('hist','test','all','follow'):
        a,b=span=period(db,p)
        ok=(t>=a)&(t+10<=b)
        for k,x in events.items():
            for name,mask in groups.items():
                if k not in ('close3','recover','normal') and name not in ('all','rest'):continue
                take=ok&mask
                if take.sum()<10:continue
                fields=detail(db,x,span,take)
                emit('rsReverse',period=p,rule=label,mode=k,group=name,**fields)


def study(db):
    f=features(db)
    v=market(db,f,f.rsi5)
    # "BNF" denotes distance-only proxies, not a claim about the trader.
    for label,signal in dict(bnf=f.bnf,bnf12=f.dev25<=-.12,bnf18=f.dev25<=-.18,ibs=f.ibs,
                              ibsStrong=f.ibsStrong,double7=f.double7,rsi5=f.rsi5,
                              overlap=f.rsi5&f.ibs).items():
        ix=np.flatnonzero(f.only&signal)
        ref=execute(db,ix,ATOPEN)
        x=execute(db,ix,Bid('open'))
        y=play(db,x,NORMAL)
        close3=play(db,ref,REFERENCE)
        fixed=play(db,ref,replace(REFERENCE,hold=10))
        recovery=play(db,ref,REC)
        seven=play(db,x,replace(NORMAL,recovery='high7'))
        cohort(db,ix,v,label,dict(close3=close3,close10=fixed,recover=recovery,normal=y,seven=seven))
        t=db.t[ix]
        v2=market(db,f,signal)
        rank=-f.value[ix]
        def account(out,mask=None,cap=.1):
            return [feed(db,out,mask=mask,sort=rank,cap=cap)]
        watch=~db.allowed[t]
        focus=watch&v.shock[t]
        panic=watch&v.upper[t]
        cases={'open':account(y),'up7':account(seven),'off5':account(y,focus),
               'off10':account(y,panic),'off5seven':account(seven,focus),
               'off10seven':account(seven,panic),'ownTail':account(y,watch&v2.top[t]),
               'stop':account(play(db,x,replace(NORMAL,risk=.07)),focus),
               'time':account(play(db,x,replace(NORMAL,recovery=''))),
               'close3':account(play(db,x,replace(NORMAL,hold=3,recovery='')))}
        compare(db,cases,('hist','test','prior','old','all','follow'),'mean',group=label,ci=False)
