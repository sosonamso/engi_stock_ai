"""Public-rule reconstructions, not claims about discretionary trader returns."""
import numpy as np
from ..data import O,C,H,L,VOL,SEG
from ..lead.signals import inverse
from .observations import extra


def activity(db,f):
    """A second-day jump or 60/120-day close breakout anchors the cost line.
    Path search returns only the FIRST tap. Future bars never unselect it.
    """
    rev=inverse(db)
    amount=extra(db)[:,0]
    now=db.tape[db.lut[db.t,db.sid],C]
    h60,h120=f.high60,f.high120
    cause=f.good&(((now>h60)&(f.rvol>=1.5))|f.second)
    first60,first120,avwap=[np.zeros(db.n,bool) for _ in range(3)]
    for group in np.array_split(np.flatnonzero(cause),20):
        if not len(group):continue
        start=db.t[group]
        t=start[:,None]+np.arange(16)
        s=db.sid[group]
        idx=db.lut[np.minimum(t,db.days-1),s[:,None]]
        p=db.tape[idx]
        c,l,v=p[:,:,C],p[:,:,L],p[:,:,VOL]
        aligned=np.logical_and.accumulate((p[:,:,SEG]==p[:,:1,SEG])&(t<db.days),axis=1)
        high=np.maximum.accumulate(p[:,:,H],axis=1)
        def add(result,mask,pivot,anchor=False):
            near=aligned&(l<=1.02*pivot)&(c>=.99*pivot)&(c<=1.05*pivot)&(c<=.97*high)
            near&=np.logical_and.accumulate((c>=.97*pivot)|(t==start[:,None]),axis=1)
            near[:,:2]=False
            z=np.flatnonzero(mask&near.any(1))
            age=near[z].argmax(1)
            target=rev[start[z]+age,s[z]]
            dry=v[z,age]<.70*v[z,0]
            valid=(target>=0)&dry
            if anchor:
                valid&=(c[z,age]>=pivot[z,age])&(amount[idx[z,age]]>0)
            result[target[valid]]=True
        for w,vals in ((first60,h60),(first120,h120)):
            level=vals[group,None]
            add(w,(now[group]>level[:,0])&(f.rvol[group]>=1.5),level)
        # Event-date volume and value through the current signal session only.
        m=amount[idx]
        price=m.cumsum(axis=1)/np.maximum(v.cumsum(axis=1),1.)
        price=np.where(np.logical_and.accumulate(m>0,axis=1),price,np.inf)
        add(avwap,f.second[group],price,True)
    return first60,first120,avwap


def limits(db,f):
    """Close near daily price-limit band. Exclude the previous 20 limit days."""
    limit=np.zeros(db.n,bool)
    z=np.flatnonzero(f.good&(f.ret>=.29))
    if not len(z):return limit
    t,s=db.t[z],db.sid[z]
    prices=db.tape[db.lut[t[:,None]+np.arange(-21,1),s[:,None]],C]
    ret=prices[:,1:]/prices[:,:-1]-1.
    limit[z]=(ret[:,:-1]<.29).all(axis=1)
    return limit


def signals(db,f):
    p60,p120,anchor=activity(db,f)
    return dict(stockbee=f.stockbee,upper=f.stockbee&f.upper,atr15=f.atr15,ep10=f.ep10,
                epATR=f.epATR,qBreak=f.qBreak,vcp=f.vcp,pivot=f.pivot,pivotMA=f.pivotMA,
                pax=p60|p120,pax120=p120,firstLimit=limits(db,f),highRed=f.highRed,
                double7=f.double7,ibs=f.ibs,ibsStrong=f.ibsStrong,rsi5=f.rsi5,rsi10=f.rsi10,
                bnf=f.bnf,grail=f.grail,second=f.second,avwap=anchor,highClose=f.highClose,
                near=f.near,inside=f.inside,coiled=f.coiled,upperATR=f.atr15&f.upper)
