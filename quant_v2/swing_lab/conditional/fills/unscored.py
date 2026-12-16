"""Distinguish missing score effects, market-wide and selection effects."""
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ...joint.accounts import effects
from ...shortlist import prepare
from ..ledger import simulate,metrics
from ..statistics import period
from .execution import plan
from .hold_points import dashboard
from .hold_trials import WINDOWS
from .missing import daily,early,moments,tomorrow,rotate
from .reentry import ERAS

EPOCH={**ERAS,'pre':('20160101','20211231')}


def review(db,o):
    t,state,value,reason,level=[o[k] for k in ('t','state','net','reason','points')]
    active=state>=3
    missing=active&(reason>0)
    low=state==3
    for p,w in EPOCH.items():
        span=period(db,w)
        use=(t>=span[0])&(t+HOLD<=span[1])
        focus=p in WINDOWS
        groups=dict(allowed=active,longLow=low,longFirst=early(o,low),longMid=state==4,longHigh=state==5,
                     disabled=~active,disabledLow=state==0,disabledMid=state==1,disabledHigh=state==2)
        if focus:
            groups.update(missing=missing,exact=missing&(o['backoff']==0),first=early(o,missing),
                          count=active&(reason==1),dates=active&(reason==2),both=active&(reason==3),
                          missingLow=missing&low,missingMid=missing&(state==4),missingHigh=missing&(state==5),
                          rated=active&(reason==0),ratedLow=low&(reason==0),ratedElse=active&~low&(reason==0))
            for a,q in [('on',active),('off',~active)]:
                for b,h in [('Low',(level>=0)&(level<50)),('Middle',(level>=50)&(level<70)),
                            ('High',level>=70),('Ninety',level>=90),('Missing',level<0)]:
                    groups[a+b]=q&h
                    emit('rsMSDay',period=p,part=a+b,**tomorrow(db,o,q&h&use))
        for k,mask in groups.items():
            flag=k in ('longLow','longFirst','missing','exact','first','rated','onHigh','offHigh','offNinety')
            emit('rsMSCase',period=p,part=k,**moments(o,mask&use,span,flag))
        for k in ('longLow','missing') if focus else ('longLow',):
            result=rotate(db,o,span,groups[k]&use,k)
            if result:emit('rsMSPlacebo',period=p,**result)
    for year in range(2016,2027):
        span=db.span(year,year)
        use=(t>=span[0])&(t+HOLD<=span[1])
        for k,mask in [('longLow',low),('missing',missing),('offHigh',~active&(level>=70))]:
            if year<2022 and k!='longLow':continue
            emit('rsMSYear',year=year,part=k,**moments(o,mask&use,span))


def alternatives(s,mon):
    def rows(kind):
        def pick(q,t):
            if not q:return []
            if kind=='noLow':return list(q) if mon.regime[t]!=3 else []
            if kind=='lowOnly':return list(q) if mon.regime[t]==3 else []
            absent=[i for i in q if mon.points[i]<0]
            valid=[i for i in q if mon.points[i]>=0]
            if kind=='discard':return valid
            if kind=='lower':return valid+absent
            if kind=='higher':return absent+valid
            if kind=='rareOnly':return absent
            raise ValueError('comparison')
        return replace(s,queue=[pick(row,t) for t,row in enumerate(s.queue)])
    return dict(standard=s,**{key:rows(key) for key in ('noLow','lowOnly','discard','lower','higher','rareOnly')})


def portfolios(db,a,mon,tag):
    sources=alternatives(a.opening,mon)
    for p,w in EPOCH.items():
        span=period(db,w)
        candidates=list(sources)
        if p not in WINDOWS:candidates=candidates[:3]
        ref=simulate(db,[a.opening],span)
        records={}
        m=dict(entry='B',group=tag,overlay='solo',period=p)
        for mode in candidates:
            r=simulate(db,[sources[mode]],span)
            if mode=='standard':np.testing.assert_allclose(ref.nav,r.nav)
            if len(r.trades)>=10:records[mode]=r
            emit('rsMSBook',mode=mode,**m,**metrics(db,r,p=='main' and tag=='regular'))
        pairs=[(k,'standard') for k in records if k!='standard']
        if pairs:
            values=np.column_stack([np.log1p(r.series()) for r in records.values()])
            for b in (20,60):
                for z in effects(values,ref.length,list(records),pairs,b,4000):
                    emit('rsMSCI',**m,block=b,**z)
        for k in ('longLow','missing'):
            if k=='missing' and p not in WINDOWS:continue
            def qualify(x):
                return mon.regime[db.t[x.ix]]==3 if k=='longLow' else mon.points[x.ix]<0
            q=[x for x in ref.trades if qualify(x)]
            a1=[x.pnl*100 for x in q]
            stats=dict(n=len(q),total=len(ref.trades),dates=len({x.day for x in q}))
            if len(q)>=10:
                stats.update(avg=np.mean(a1),win=100*np.mean(np.asarray(a1)>0),
                            pnl=sum(x.proceeds-x.cost for x in q)/1.e6)
            emit('rsMSPaid',period=p,group=tag,mode=k,**stats)


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    for tag in ('regular','hard'):
        a=plan(db,top,tag)
        if tag=='regular':
            o=daily(db,mon,a)
            review(db,o)
        portfolios(db,a,mon,tag)
        print('MISSING_READY',tag,flush=True)
