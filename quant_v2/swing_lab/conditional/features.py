"""End-of-session measurements. Inputs stop at the decision close."""
from types import SimpleNamespace
import numpy as np
from ..data import SEG,O,C,H,L,RAW,VOL
from ..evaluate import emit
from .observations import extra
from .statistics import period


def smooth(x,n,alpha=None):
    # Wilder initialization, followed by an exponential recursion.
    if alpha is None:alpha=1./n
    v=x[:,:n].mean(axis=1)
    for j in range(n,x.shape[1]):v+=alpha*(x[:,j]-v)
    return v


def rsi2(close):
    d=np.diff(close,axis=1)
    p=smooth(np.maximum(d,0),2)
    total=smooth(np.abs(d),2)
    return np.divide(100.*p,total,out=np.full_like(p,50.),where=total>0)


def adx(h,l,n=14):
    """Absolute DI spread divided by DI sum cancels the common smoothed TR."""
    up,dn=np.diff(h,axis=1),-np.diff(l,axis=1)
    plus=np.where((up>0)&(up>dn),up,0.)
    minus=np.where((dn>0)&(dn>up),dn,0.)
    p,m=plus[:,:n].mean(1),minus[:,:n].mean(1)
    def dx():
        return np.divide(abs(p-m),p+m,out=np.zeros_like(p),where=p+m>0)
    score=dx()/n
    for j in range(n,up.shape[1]):
        p+=(plus[:,j]-p)/n
        m+=(minus[:,j]-m)/n
        if j<2*n-1:score+=dx()/n
        else:score+=(dx()-score)/n
    return 100*score


def true_range(c,h,l):
    return np.maximum(c[:,:-1],h[:,1:])-np.minimum(c[:,:-1],l[:,1:])


def measure(c,h,l,v,raw,amount,first):
    """Close history 252, high/low 126, volume/adjustment 21, amounts 21."""
    now,prev=c[:,-1],c[:,-2]
    c0=c[:,-126:]
    prior=c0[:,:-1]
    avg=v[:,:-1].mean(1)
    tr=true_range(c0,h,l)
    atr=tr[:,-15:-1].mean(1)
    atr5=tr[:,-19:-5].mean(1)
    direction=prior[:,-10:]<c0[:,-12:-2]
    down=np.where(direction,v[:,-11:-1],0).max(axis=1)
    hh=h[:,-61:-1].max(1)
    hh120=h[:,-121:-1].max(1)
    width=h[:,-1]-l[:,-1]
    clv=np.divide(now-l[:,-1],width,out=np.full(len(now),.5),where=width>0)
    def span(a,b):
        return h[:,a:b].max(1)/l[:,a:b].min(1)-1.
    fast=span(-6,-1)
    mid=span(-16,-6)
    back=span(-36,-16)
    low7=now<=c[:,-7:].min(1)+1.e-9
    ma20=c[:,-20:].mean(1)
    ma50=c[:,-50:].mean(1)
    ma200=c[:,-200:].mean(1)
    ema=smooth(c[:,-126:],20,2./21)
    gap=first/prev-1.
    rising=now>prev
    ret=now/prev-1.
    above=now>ma200
    rsi=rsi2(c[:,-81:])
    ibs=(clv<=.20)&(width>0)
    roll=lambda a,k: a[:,-k-1:-1].mean(1)
    hi20=h[:,-21:-1].max(1)
    surge=(v[:,-1]>=2*avg)
    priorTrend=(prev>=1.20*c[:,-62:-1].min(1))&(roll(c,50)>roll(c,150))
    dry=(v[:,-6:-1].mean(1)<=.8*avg)
    q=SimpleNamespace(
        value=amount[:,-1],turn=np.median(amount[:,1:],axis=1),
        turnPrev=np.median(amount[:,:20],axis=1),valid=(amount>0).all(axis=1),
        rsi=rsi,atr=atr,rvol=v[:,-1]/avg,ret=ret,clv=clv,gap=gap,
        pos200=above,ma5=now>c[:,-5:].mean(1),
        ret5=now/c[:,-6]-1.,upper=clv>=.7,
        atrMove=(now-prev)/np.maximum(atr,1.e-12),
        atrFive=(now-c[:,-6])/np.maximum(atr5,1.e-12),
        dev25=now/c[:,-25:].mean(1)-1.,fromHigh=now/hi20-1.,
        high60=hh,high120=hh120,
        quiet=dry&(fast<.10),
        volUp=(raw[:,-1]>raw[:,-2])&(raw[:,-1]>100000),
        vdry=(v[:,-1]<=.8*avg),
        stockbee=(ret>=.04-1.e-10)&(raw[:,-1]>raw[:,-2])&(raw[:,-1]>100000),
        atr15=((now-prev)>=1.5*atr-1.e-10)&(raw[:,-1]>raw[:,-2])&(raw[:,-1]>100000),
        ep10=(gap>=.10-1.e-10)&surge,
        epATR=(first-prev>=2*atr-1.e-10)&surge,
        pivot=rising&(v[:,-1]>down)&(down>0),
        pivotMA=rising&(v[:,-1]>down)&(down>0)&(now>=ma50)&(l[:,-1]<=ma20*1.03),
        vcp=(now>hi20)&(fast<mid)&(mid<back)&dry&priorTrend&(v[:,-1]>=1.5*avg),
        qBreak=(now>hi20)&(prev>=1.25*c[:,-62:-1].min(1))&(fast<.10)&
               (mid<.20)&(v[:,-1]>=1.5*avg)&(prev>=roll(c,20)),
        inside=(h[:,-1]<=h[:,-2])&(l[:,-1]>=l[:,-2])&(now>ma50)&(ma50>ma200),
        highRed=(h[:,-1]>hh120)&(now<first),
        highClose=(now>hh)&(v[:,-1]>=1.5*avg),
        second=surge&(ret>=.06-1.e-10)&(clv>=.70),
        rsi5=above&(rsi<5),rsi10=above&(rsi<10),
        double7=above&low7,ibs=ibs&(now<=.95*hi20),
        ibsStrong=ibs&(now<=.90*hi20)&above,
        bnf=(now<=.85*c[:,-25:].mean(1)),
        grail=(adx(h,l)>=30)&(l[:,-1]<=ema)&(now>=ema)&(ema>ma50)&(prev>roll(c,20)),
        coiled=priorTrend&dry&(fast<mid)&(mid<back)&(hi20/now<=1.05)&(now<=hi20),
        near=(now>=.95*hh)&(now<=hh)&(now>ma20)&(ma20>ma50),
        ibsLow=ibs,through=now>hi20)
    return vars(q)


def features(db,first='20150101'):
    start=max(251,np.searchsorted(db.dates,first))
    cat=extra(db)
    f=SimpleNamespace(good=np.zeros(db.n,bool),board=cat[db.lut[db.t,db.sid],1])
    for i in range(int(np.searchsorted(db.t,start)),db.n,4096):
        a=np.arange(i,min(i+4096,db.n))
        t,s=db.t[a],db.sid[a]
        p=db.lut[t[:,None]+np.arange(-251,1),s[:,None]]
        seg=db.tape[p,SEG]
        keep=(seg[:,-1]>0)&(seg[:,-1:]==seg).all(axis=1)
        p,a=p[keep],a[keep]
        if not len(a):continue
        f.good[a]=True
        c=db.tape[p,C]
        h,l=[db.tape[p[:,-126:],col] for col in (H,L)]
        recent=p[:,-21:]
        v=db.tape[recent,VOL]
        am=cat[recent,0]
        raw=np.rint(v*db.tape[recent,O]/db.tape[recent,RAW])
        q=measure(c,h,l,v,raw,am,db.tape[p[:,-1],O])
        for k,x in q.items():
            if not hasattr(f,k):setattr(f,k,np.zeros(db.n,x.dtype))
            getattr(f,k)[a]=x
    f.active=f.good&f.valid&(f.turn>=3e9)
    f.previous=f.good&f.valid&(f.turnPrev>=3e9)
    f.only=f.active&(db.t>=np.searchsorted(db.dates,'20160101'))
    return f


def cover(db,f):
    for p in ('hist','follow','old','prior','test','all'):
        a,b=period(db,p)
        span=(db.t>=a)&(db.t<=b)
        for m in (-1,0,1):
            mask=span&((f.board==m)|(m==-1))
            n=mask&f.active
            emit('rsUniverse',period=p,market=m,observations=mask.sum(),continuous=(f.good&mask).sum(),
                 allAmount=(mask&f.good&f.valid).sum(),eligible=n.sum(),prior20=(mask&f.previous).sum(),
                 days=len(np.unique(db.t[n])),names=len(np.unique(db.sid[n])),
                 mean=100*f.ret[n].mean(),first=db.dates[a],last=db.dates[b])
