"""Daily replicas: identical timing and costs across rules, with fixed exits."""
from dataclasses import replace
import numpy as np
from ..data import SEG,O,RAW,C
from ..evaluate import emit
from .features import features,cover
from .setups import signals
from .orders import Bid,execute
from .outcome import Exit,play,RECOVER,BREAK
from .statistics import period,weights
from ..multiscale.measure import band

ATOPEN=Bid('open',slip=0.,ceiling=.31)
REFERENCE=Exit(hold=3,risk=1.,gain=10.,flat=.004,tick=False,through=0.,slip=0.)


def clock(y,cond):
    a=y.net[cond]*100.
    n=len(a)
    won=a>0
    total=np.bincount(y.t[cond])
    return dict(n=n,win=100*won.mean(),ev=a.mean(),median=np.median(a),
                profit=a[won].mean() if won.any() else None,loss=-a[~won].mean() if not won.all() else None,
                days=(total>0).sum(),issuers=len(np.unique(y.start.sid[cond])),
                recovery=(y.reason[cond]==RECOVER).sum(),broken=(y.reason[cond]==BREAK).sum(),
                hold=(y.end[cond]-y.start.day[cond]+1).mean(),tail=np.sort(a)[:max(1,n//20)].mean(),
                perday=(np.bincount(y.t[cond],weights=a)[total>0]/total[total>0]).mean(),
                clear=a[y.reason[cond]!=BREAK].mean() if (y.reason[cond]!=BREAK).any() else None)


def matrix(db,ix,f,table,periods=('hist','follow','old','prior','test'),*,scope='median',holds=(1,3,5,10)):
    x=execute(db,ix,ATOPEN)
    for days in holds:
        y=play(db,x,replace(REFERENCE,hold=days))
        for p in periods:
            a,b=period(db,p)
            mask=(x.t>=a)&(x.t+days<=b)
            active=mask&x.fill
            if active.sum()<10:continue
            records={}
            for name,flag in table.items():
                take=flag[ix]&active
                if take.sum()<10:continue
                yes=flag[ix]&mask
                m=clock(y,take)
                m['orders']=yes.sum()
                m['entryGap']=100*(x.raw[take]/x.base[take]-1).mean()
                m['positiveGap']=100*(x.raw[take]>x.base[take]).mean()
                m['rvol']=f.rvol[ix[take]].mean()
                records[name]=m
            if not records:continue
            if days==3:
                # Global overlapping rule family. Reuse sampled trading dates.
                arr=np.zeros((b-a+1,2*len(records)))
                for j,k in enumerate(records):
                    q=active&table[k][ix]
                    a0=x.t[q]-a
                    arr[:,j]=np.bincount(a0,weights=y.net[q]*100,minlength=len(arr))
                    arr[:,j+len(records)]=np.bincount(a0,minlength=len(arr))
                for d in (20,60):
                    total,n=np.split(weights(len(arr),d)@arr,2,axis=1)
                    ok=(n>0).mean(0)>.975
                    vals=total/np.maximum(n,1.)
                    if ok.any():
                        valid=(n[:,ok]>0).all(1)
                        if valid.sum()<2500:continue
                        point=np.array([v['ev'] for v in records.values()])[ok]
                        both,own=band(vals[valid][:,ok],point)
                        for j,k in enumerate(np.array(list(records))[ok]):
                            records[k]['d'+str(d)]=dict(joint=both[:,j],interval=own[:,j])
            for name,r in records.items():
                emit('rsFixed',rule=name,period=p,holdDays=days,scope=scope,**r)


def study(db):
    f=features(db)
    cover(db,f)
    candidates=signals(db,f)
    union=np.logical_or.reduce(list(candidates.values()))
    matrix(db,np.flatnonzero(f.only&union),f,candidates)
    matrix(db,np.flatnonzero(f.previous&union&(db.year[db.t]>=2016)),f,candidates,
           periods=('hist','follow'),scope='earlier',holds=(3,))
