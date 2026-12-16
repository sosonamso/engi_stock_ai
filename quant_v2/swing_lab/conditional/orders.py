"""Freeze thresholds at T and step forward without inspecting future volume.

The raw currency ladder applies to ordinary shares only. A conditional buy is
modelled as an instruction triggered by trades. This is not a broker client.
"""
from dataclasses import dataclass, replace
import numpy as np
from ..data import SEG,O,C,H,L,RAW,FEE
from .observations import begin

NEW='20230125'


def ticks(price,board,modern=True):
    p=np.asarray(price)
    old=np.select([p<1000,p<5000,p<10000,p<50000,(p<100000)|(np.asarray(board)==1),p<500000],
                  [1,5,10,50,100,500],1000)
    new=np.select([p<2000,p<5000,p<20000,p<50000,p<200000,p<500000],
                  [1,5,10,50,100,500],1000)
    return np.where(modern,new,old)


def snap(p,board,modern,how='up'):
    p=np.round(np.asarray(p,dtype=float),7)
    t=ticks(p,board,modern)
    if how=='up':return t*np.ceil(p/t-1.e-10)
    if how=='down':return t*np.floor(p/t+1.e-10)
    if how=='above':return t*(np.floor(p/t+1.e-10)+1.)
    raise ValueError('snap method')


@dataclass(frozen=True)
class Bid:
    kind: str='rim'
    wait: int=1
    gap: str='cancel'  # cancel, rest, market, skip, worst
    chase: float=.015
    ceiling: float=.05
    slip: float=.001
    cross: float=.001
    refresh: bool=False
    abandon: bool=True
    proof: str='through'  # through, touch, fullCap


@dataclass
class Fills:
    ix: np.ndarray
    t: np.ndarray
    sid: np.ndarray
    board: np.ndarray
    seg: np.ndarray
    ratio: np.ndarray  # raw divided by adjusted price as of T
    base: np.ndarray   # T close in raw won
    price: np.ndarray
    cap: np.ndarray
    reserve: np.ndarray
    day: np.ndarray
    raw: np.ndarray
    late: np.ndarray
    atgap: np.ndarray
    rested: np.ndarray
    cancel: np.ndarray
    wait: int
    closed: np.ndarray=None  # first release session (not available to sizing)

    @property
    def fill(self):return self.day>=0
    @property
    def basis(self):return np.where(self.fill,self.raw/self.ratio,1.)


def modern_flags(db,dates):
    return dates>=np.searchsorted(db.dates,NEW)


def lines(c,h,atr,board,modern,bid,pivot=None):
    """All inputs are in raw won. 'pivot' is an observed price, not an entry."""
    if bid.wait<1 or min(bid.slip,bid.cross,bid.chase,bid.ceiling)<0:raise ValueError('bid')
    if bid.proof not in ('through','touch','fullCap'):raise ValueError('proof')
    if bid.gap not in ('cancel','rest','market','skip','worst'):raise ValueError('gap')
    def floor(p):return snap(p,board,modern,'down')
    def ceil(p):return snap(p,board,modern)
    if bid.kind=='open':
        price=np.zeros_like(c)
    elif bid.kind in ('high','rim'):
        if bid.kind=='rim' and pivot is None:raise ValueError('pivot')
        price=snap(h if bid.kind=='high' else pivot,board,modern,'above')
    elif bid.kind=='custom':
        price=ceil(pivot)
    elif bid.kind in ('halfATR','atr','atr15'):
        price=ceil(c+atr*{'halfATR':.5,'atr':1.,'atr15':1.5}[bid.kind])
    elif bid.kind in ('plus05','plus1','plus2','plus3','plus4'):
        price=ceil(c*(1+dict(plus05=.005,plus1=.01,plus2=.02,plus3=.03,plus4=.04)[bid.kind]))
    else:raise ValueError('unknown trigger')
    lim=c*(1+bid.ceiling)
    if bid.kind!='open':lim=np.minimum(lim,price*(1+bid.chase))
    if bid.gap=='market':lim=c*1.31
    return price,floor(lim)


def execute(db,ix,bid,pivot=None):
    """One initial instruction per event. Multi-day instructions cancel on a
    factor change, a prior invalid close or a gap violation, never retroactively.
    Resting sensitivity: a gap through the cap can only buy on a subsequent
    retreat through that limit. No earlier high qualifies as a profit.
    """
    ix=np.asarray(ix,int)
    t,s,q,b=begin(db,ix)
    f=q[:,RAW]/q[:,O]
    raw_c=np.round(q[:,C]*f,6)
    raw_h=np.round(q[:,H]*f,6)
    n=len(t)
    price,cap=lines(raw_c,raw_h,raw_c*db.x[ix,32],b,modern_flags(db,t+1),bid,
                    None if pivot is None else np.asarray(pivot)*f)
    if bid.kind!='open' and np.any(price<=raw_c):
        raise ValueError('must be above close')
    x=Fills(ix,t,s,b,q[:,SEG],f,raw_c,price,cap,cap*(1+FEE),
            np.full(n,-1,int),np.zeros(n),*[np.zeros(n,bool) for _ in range(3)],
            np.full(n,'',dtype='U12'),bid.wait)
    x.cancel[price>cap]='cap'
    x.closed=np.where(price>cap,t,t+bid.wait)
    for k in range(1,bid.wait+1):
        i=np.flatnonzero((x.cancel=='')&~x.fill&(t+k<db.days))
        if not len(i):break
        u=t[i]+k
        a=db.tape[db.lut[u,s[i]]]
        r=f[i]
        good=(a[:,SEG]==x.seg[i])&np.isclose(a[:,RAW],a[:,O]*r,rtol=1.e-6,atol=0.)
        op=a[:,RAW]
        high=np.round(a[:,H]*r,5)
        low=np.round(a[:,L]*r,5)
        modern=modern_flags(db,u)
        goal,limit=price[i],cap[i]
        prev=db.tape[db.lut[u-1,s[i]],C]*r
        if bid.refresh and k>1:
            limit=np.minimum(limit,snap(prev*(1+bid.ceiling),b[i],modern,'down'))
        # Existing instructions are not silently moved across a tick reform.
        good&=(snap(limit,b[i],modern)==limit)&(snap(goal,b[i],modern)==goal)
        reach=high>=goal-1.e-7
        above=(op>=goal)
        jump=(op>limit)
        rest=jump&(bid.gap=='rest')&(bid.kind!='open')
        held=(high==low)
        late=~above
        status=np.full(len(i),'',dtype='U12')
        def mark(cond,value):status[(status=='')&cond]=value
        mark(~good,'adjust')
        mark((goal>limit),'cap')
        mark(jump&~rest,'gap')
        if bid.gap=='skip' and bid.kind!='open':mark(above,'gap')
        mark(held&reach,'locked')
        if bid.kind=='open':
            fillprice=op*(1+bid.slip)
            mark(fillprice>limit+1.e-7,'gap')
            crossed=np.ones(len(i),bool)
        else:
            fillprice=snap(np.maximum(goal,op)*(1+bid.slip),b[i],modern)
            if bid.gap=='worst':fillprice=limit.copy()
            fillprice=np.where(rest,limit,fillprice)
            crossed=np.where(rest,low<=limit*(1-bid.cross)+1.e-7,
                     (high>=fillprice-1.e-7)&(above|(high>=goal*(1+bid.cross)-1.e-7)))
            if bid.proof!='through':
                # Sensitivity with no qualifying post-touch high. Treat an
                # immediate bearish reversal as filled. Charging the full
                # limit is an adverse cost bound even when no print occurred
                # there. Explicitly not a reconstructed intraday trade.
                crossed=np.where(rest,low<=limit*(1-bid.cross)+1.e-7,reach)
                if bid.proof=='fullCap':fillprice=limit.copy()
                else:fillprice=np.minimum(fillprice,limit)
            mark(reach&(fillprice>limit+1.e-7),'slipCap')
            mark(reach&~crossed,'touch')
        ok=(status=='')&crossed
        j=i[ok]
        x.day[j],x.raw[j]=u[ok],fillprice[ok]
        x.late[j]=late[ok]|rest[ok]
        x.atgap[j]=above[ok]&(bid.kind!='open')
        x.rested[j]=rest[ok]
        assert (x.raw[j]>0).all() and (x.raw[j]<=cap[j]+.00001).all()
        if bid.abandon and pivot is not None:mark(~ok&(a[:,C]<.94*np.asarray(pivot)[i]),'lost')
        if k==bid.wait:mark(~ok,'expire')
        x.cancel[i]=status
        x.closed[i]=np.where(ok|(status!=''),u,x.closed[i])
    x.cancel[~x.fill&(x.cancel=='')]='immature'
    assert ((x.cancel=='')==x.fill).all() and (x.day[x.fill]>x.t[x.fill]).all()
    return x
