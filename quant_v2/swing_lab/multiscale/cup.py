"""Rule-derived cup labels and non-selected controls. Never use future landmarks."""
from dataclasses import dataclass
import numpy as np
from .bars import calendar,bars,bounds
from ..data import SEG,O,C,H,L,VOL
from ..pullback.events import Events
from ..lead.signals import dedup
from ..lead.industry import history


@dataclass
class Cups:
    e: Events
    mask: dict
    geometry: dict
    def cut(self,i):
        return Cups(self.e.subset(i),{k:v[i] for k,v in self.mask.items()},
                    {k:v[i] for k,v in self.geometry.items()})


def form(x,weekly=False):
    """Labeled deliberately with prices observable on the right edge.
    x is [sample, time, (open, close, high, low, average volume, sessions)].
    Returns nested criteria, with no future-constrained candidate generator.
    """
    unit=1 if weekly else 5
    span=5*unit
    n,m,_=x.shape
    if m<41*unit+1:raise ValueError('price history')
    i=np.arange(n)
    p=np.arange(m)[None,:]
    _,c,h,l,v,days=x.transpose((2,0,1))
    right=m-1-np.argmax(h[:,-1:-span-1:-1],axis=1)
    r=h[i,right]
    # If the maximum itself is last, compute a neutral zero-depth handle.
    after=p>right[:,None]
    hl=np.minimum(np.where(after,l,np.inf).min(1),r)
    handle=1.-hl/r
    age=m-1-right
    near=c[:,-1]/r
    feasible=(age>=unit)&(near>=.94-1.e-9)&(handle>=.02-1.e-9)&(handle<=.12+1.e-9)
    right_window=right[:,None]+np.arange(-6*unit,-24*unit-1,-1)
    left=right_window[i,h[i[:,None],right_window].argmax(1)]
    lh=h[i,left]
    pre=left[:,None]+np.arange(-12*unit,0)
    before=c[i[:,None],pre].min(1)
    prior=lh/before-1.
    inner=(p>left[:,None])&(p<right[:,None])
    t=np.argmin(np.where(inner,l,np.inf),axis=1)
    low=l[i,t]
    bottom=(t-left)/(right-left)
    depth=1-low/lh
    fraction=(inner&(c<=low[:,None]+.30*(lh-low)[:,None])).sum(1)/(right-left-1)
    recovery=r/lh-1.
    overrun=np.where(inner,h,-np.inf).max(1)/np.maximum(lh,r)-1.
    base=(depth>=.12-1.e-9)&(depth<=.35+1.e-9)&(np.abs(recovery)<=.05+1.e-9)&(overrun<=.03+1.e-9)
    high=hl>=(low+lh)*.5-1.e-9
    middle=(bottom>=.2)&(bottom<=.8)
    rounded=middle&(fraction>=.15)
    advance=prior>=.20-1.e-9
    loose=feasible&base&high
    strict=loose&advance&rounded
    # Weight by observed session count on holiday-shortened weeks.
    before_vol=(p<=right[:,None])&(p>right[:,None]-10*unit)
    def mean(mask):
        weight=mask*days
        return (weight*v).sum(1)/np.maximum(weight.sum(1),1.)
    rel=mean(after)/mean(before_vol)
    dry=feasible&(rel<=.80)
    flags=dict(feasible=feasible,base=base&feasible,loose=loose,round=loose&rounded,
               noRise=loose&rounded&~advance,pointed=loose&advance&middle&~rounded,
               offcenter=loose&advance&~middle,shallow=loose&~rounded,strict=strict,
               dry=dry,quiet=strict&dry,loud=strict&~dry,noCup=feasible&~strict)
    vals=dict(left=m-1-left,right=age,trough=m-1-t,width=right-left,rim=r,
              bottom=low,depth=depth,handle=handle,recovery=recovery,close=near,
              location=bottom,floor=fraction,prior=prior,relative=rel)
    return flags,vals


def sector_up(db):
    labels=np.memmap(db.root/'peers',dtype='f8',mode='r').reshape(-1,3)[:,0]
    ranks=history(db,labels)
    return (ranks[:,0]>=.70)&(ranks[:,1]>=.50)


def take(cups,flag=None,cool=10):
    e=cups.e
    use=np.arange(len(e)) if flag is None else np.flatnonzero(flag)
    return cups.cut(use[dedup(e.sid[use],e.t[use],cooldown=cool)])


def scan(db,valid,cal,weekly=False,confirm=False,fridays=False,limit=4096):
    """Candidate population is selected on *completed* bars. No future
    knowledge is required even at the very end of the panel.
    """
    check=valid.copy()
    if weekly or fridays:check&=cal.weekday[db.t]==4
    check&=db.t>=220
    candidates=np.flatnonzero(check)
    parts=[]
    for i in range(0,len(candidates),limit):
        ids=candidates[i:i+limit]
        # First gate is cheap and exactly equivalent to the final gate.
        if not weekly:
            t=db.t[ids]
            ix=db.lut[t[:,None]-int(confirm)+np.arange(-24,1),db.sid[ids,None]]
            high=db.tape[ix,H]
            r=high.max(1)
            now=db.tape[db.lut[t,db.sid[ids]],C]
            if confirm:
                ids=ids[now>r]
            else:
                age=np.argmax(high[:,::-1],axis=1)
                low=np.where(np.arange(25)[None,:]>=(25-age[:,None]),db.tape[ix,L],np.inf).min(1)
                move=1-low/r
                ids=ids[(age>=5)&(now>=r*(.94-1.e-9))&(move>=.02-1.e-9)&(move<=.12+1.e-9)]
        if not len(ids):continue
        width=42 if weekly else 206
        data,_=bars(db,cal,ids,width+int(confirm),'friday' if weekly else 'daily')
        past=data[:,:width]
        flags,meta=form(past,weekly)
        size=4 if weekly else 20
        days=past[:,-size:,5]
        avg=(past[:,-size:,4]*days).sum(1)/days.sum(1)
        burst=(data[:,-1,4]>=1.5*avg)
        q=data[:,-1,1]>meta['rim'] if confirm else flags['feasible']
        if not weekly:
            assert q.all()
        if confirm:assert np.all(data[q,-1,1]>meta['rim'][q])
        if not q.any():continue
        flags['burst']=burst if confirm else np.zeros(len(q),bool)
        flags['launch']=flags['strict']&flags['burst']
        if weekly:
            aa,bb=bounds(cal,db.t[ids],width+int(confirm),'friday')
            times=bb[np.arange(len(ids)),width-1-meta['right']]
        else:
            times=db.t[ids]-int(confirm)-meta['right']
        parts.append((ids[q],times[q],{k:v[q] for k,v in flags.items()},{k:v[q] for k,v in meta.items()}))
    if not parts:raise ValueError('empty candidate window')
    ix,day=(np.concatenate([part[j] for part in parts]) for j in (0,1))
    flags,z=({k:np.concatenate([part[j][k] for part in parts]) for k in parts[0][j]} for j in (2,3))
    t=db.t[ix]
    assert (day<=t).all() and (np.diff(t)>=0).all()
    e=Events(ix,t,db.sid[ix],z['rim'],day,z['bottom'],t)
    flags['all']=np.ones(len(t),bool)
    return Cups(e,flags,z)


def annotate(cups,tr,up,db):
    m=cups.mask.copy()
    ids=cups.e.ix
    m.update(trend=tr.trend[ids],leaders=up[ids],strong=m['strict']&tr.trend[ids],
             elite=m['quiet']&tr.trend[ids],peer=m['strict']&up[ids],
             quietPeer=m['quiet']&up[ids],complete=m['launch']&m['quiet']&tr.trend[ids],
             quietLaunch=m['launch']&m['quiet'],ready=m['feasible']&m['dry'],
             anyQuietLeader=m['dry']&up[ids],active=m['strict']&db.allowed[cups.e.t],
             paused=m['strict']&~db.allowed[cups.e.t])
    return Cups(cups.e,m,cups.geometry)
