"""Trade paths and protective exits for a previously frozen list of orders."""
from dataclasses import dataclass
import numpy as np
from ..data import SEG,O,C,H,L,RAW,FEE
from .orders import snap,modern_flags

VOID,HIT,STOP,TIME,BREAK,RECOVER=range(6)


@dataclass(frozen=True)
class Exit:
    hold: int=20
    gain: float=.15
    risk: float=.07
    slip: float=.001
    through: float=.001
    haircut: float=.30
    stop_extra: float=0.
    path: str='adverse'  # favorable low before intraday fill, or close
    recovery: str=''     # ma5, high7, ma20, ema10
    final: str='close'
    flat: float=-1.
    # For price-only reference cases no cost is embedded in the entry.
    tick: bool=True


SLOW=Exit()
FAST=Exit(hold=10,gain=.08,risk=.04)


@dataclass
class Result:
    start: object
    stop: np.ndarray
    reason: np.ndarray
    end: np.ndarray
    net: np.ndarray
    gap: np.ndarray
    locked: np.ndarray
    tie: np.ndarray
    unknown: np.ndarray
    duration: int
    sale_slip: float=.001

    @property
    def t(self):return self.start.t
    @property
    def fill(self):return self.start.fill
    @property
    def hit(self):return self.reason==HIT


def crossing(db,when,sid,k):
    if k=='ma5':width=5
    elif k=='high7':width=7
    elif k=='ma20':width=20
    elif k=='ema10':width=60
    else:raise ValueError('recovery signal')
    if np.any(when<width-1):raise ValueError('history')
    c=db.tape[db.lut[when[:,None]+np.arange(1-width,1),sid[:,None]],C]
    if k=='high7':return c[:,-1]>=c.max(1)-1.e-9
    if k=='ema10':
        v=c[:,0]
        for j in range(1,width):v+=(c[:,j]-v)*(2./11.)
        return c[:,-1]<v
    return c[:,-1]>c.mean(axis=1)+1.e-9


def play(db,x,rule=SLOW,risk=None,reward=None):
    """All cash proceeds in net returns, no partial position sales.
    A broken continuous price segment is absorbing, written down immediately.
    Blocked liquidation rolls until expiry, then takes the same haircut.
    """
    n=len(x.t)
    if rule.final not in ('open','close') or rule.path not in ('adverse','lowFirst','close','best'):
        raise ValueError('exit')
    if rule.hold<1 or (rule.flat>=0 and rule.tick):raise ValueError('terms')
    loss=np.broadcast_to(rule.risk if risk is None else risk,(n,))
    gain=np.broadcast_to(rule.gain if reward is None else reward,(n,))
    if not (gain>0).all():raise ValueError('reward')
    if not ((loss>0)&(loss<=1)).all():raise ValueError('risk')
    y=Result(x,loss,np.zeros(n,'i1'),np.full(n,-1,int),np.zeros(n),
             *[np.zeros(n,bool) for _ in range(4)],rule.hold+x.wait-1,rule.slip)
    basis=x.basis
    mark=np.ones(n)
    pending=np.zeros(n,'i1')
    i=np.flatnonzero(x.fill)
    for j in range(rule.hold):
        if not len(i):break
        u=x.day[i]+j
        eligible=u<db.days
        i,u=i[eligible],u[eligible]
        if not len(i):break
        bar=db.tape[db.lut[u,x.sid[i]]]
        ok=(bar[:,SEG]==x.seg[i])
        op,cl,hi,lo=bar[:,O:L+1].T/basis[i]
        low=1.-loss[i]
        goal=1.+gain[i]
        if rule.tick:
            ratio=bar[:,RAW]/np.where(ok,bar[:,O],1.)
            ref=np.where(ok,basis[i]*ratio,1.)
            modern=modern_flags(db,u)
            if reward is not None or rule.gain<5:goal=snap(ref*goal,x.board[i],modern)/ref
            low=snap(ref*low,x.board[i],modern,'down')/ref
        block=ok&(hi==lo)&(hi<mark[i]*np.where(u<np.searchsorted(db.dates,'20150615'),.86,.72))
        y.locked[i]|=block
        if j==0:
            op=np.ones(len(i))
            unsure=x.late[i]&(lo<=low+1.e-10)&(cl>low+1.e-10)
            y.unknown[i]=unsure
            if rule.path in ('lowFirst','best'):
                lo=np.where(x.late[i]&~x.rested[i],np.minimum(1.,cl),lo)
            # A cross of a resting limit from above can happen after the high.
            hi=np.where(x.rested[i],np.maximum(1.,cl),hi)
        action=pending[i].copy()
        sale=op.copy()
        def sell(condition,kind,price):
            hit=(action==0)&condition
            action[hit]=kind
            sale[hit]=np.broadcast_to(price,op.shape)[hit]
        if j==rule.hold-1 and rule.final=='open':
            sell(True,TIME,op)
        cut=lo<=low+1.e-10
        win=hi>=goal*(1+rule.through)-1.e-10
        if rule.path!='close':sell(op<=low+1.e-10,STOP,op)
        sell(op>=goal-1.e-10,HIT,op)
        y.tie[i]|=(action==0)&cut&win&ok&~block
        if rule.path=='best':sell(win,HIT,goal)
        if rule.path!='close':sell(cut,STOP,low)
        sell(win,HIT,goal)
        if j==rule.hold-1:sell(True,TIME,cl)
        action[block]=0
        stranded=~ok|(block&(j==rule.hold-1))
        current=np.where(ok,cl,mark[i])
        action[stranded]=BREAK
        sale[stranded]=current[stranded]*(1-rule.haircut)
        y.gap[i]|=(action==STOP)&(op<low-1.e-9)
        done=action!=0
        y.reason[i[done]]=action[done]
        y.end[i[done]]=u[done]
        if rule.flat>=0:
            value=sale-1.-rule.flat
        else:
            sale*=np.where(action==STOP,1.-rule.stop_extra,1.)
            value=sale*(1-rule.slip)*(1-FEE-db.tax[u])/(1+FEE)-1.
        y.net[i[done]]=value[done]
        pending[i[block]]=STOP
        if rule.path=='close':pending[i[~done&(cl<=low+1.e-10)]]=STOP
        mark[i]=current
        if rule.recovery:
            wait=~done&(pending[i]==0)
            check=i[wait]
            if len(check):
                pending[check[crossing(db,u[wait],x.sid[check],rule.recovery)]]=RECOVER
        i=i[~done]
    complete=x.fill&(x.day+rule.hold<=db.days)
    assert (y.end[complete]>=x.day[complete]).all() and (y.end[complete]<x.day[complete]+rule.hold).all()
    assert np.isfinite(y.net).all() and (y.net[~x.fill]==0).all()
    return y
