"""Regime specialists. Pool all days with a shrinkage term; estimate separate
cross-sections on recovery, trend, and residual dates. One annual forecast.
"""
import numpy as np

from ..data import training_targets, SEG,O,C,HOLD
from ..evaluate import emit
from ..stages import low_atr
from .common import top, allow, states, train, audit, truncate, development
from .book import Strategy
from .recovery import blend
from .discovery import normalize


TARGETS = ('barrier','mean','floor','safety','agree')


def response(db,t):
    """Matures at t+21. Stress a one-session miss with the original stop fraction."""
    sl=db.sl(t)
    sid=db.sid[sl]
    end=t+HOLD+1
    assert end<db.days
    ref=db.tape[db.lut[t,sid]]
    following=db.tape[db.lut[t+1,sid]]
    path=db.lut[t+2:end+1,sid]
    _,late=training_targets(path,db.tape,ref[:,SEG],following[:,C],
                            db.stops[sl],db.tax[t+2:end+1])
    x=db.net[sl]
    u=db.utility[sl]
    keep=np.isfinite(x)&np.isfinite(u)&np.isfinite(late)&(ref[:,SEG]==following[:,SEG])
    if keep.sum()<80:return None,None
    a=np.clip(x[keep],-.20,.20)
    b=np.clip(late[keep],-.20,.20)
    mean=(a+b)*.5
    worst=np.minimum(a,b)
    sigma=np.maximum(.04,db.stops[sl][keep])
    tasks=np.column_stack((u[keep],mean,worst,
          (mean+np.minimum(worst+.04,0)*.5)*(.08/sigma),
          .08*((worst>0).astype(float)-(np.maximum(a,b)<0))))
    return keep,tasks-tasks.mean(0)


def design(z,rich):
    if not rich:return np.column_stack((z,z*z,z*z*z))
    # Risk, liquidity and trend interactions with all other signals.
    return np.column_stack((z,z*z,z*z*z,z*z[:,[32]],z*z[:,[44]],z*z[:,[5]]))


def regimes(db,low=.45):
    a,b=db.breadth.T
    delta=np.r_[0,np.diff(a)]
    return np.where((b<low)&(delta>0),0,np.where(a>=.5,1,2))


def collect_moments(db,rich=True,low=.45):
    sid=regimes(db,low)
    grams={}
    for t in range(db.days-HOLD-1):
        if db.year[t]<2011 or db.ptr[t+1]-db.ptr[t]<80:continue
        m=db.year[t+HOLD+1]
        if m>=db.year[-1]:break
        ok,y=response(db,t)
        if ok is None:continue
        z=design(db.z[db.sl(t)][ok].astype(float),rich)
        z-=z.mean(0)
        key=(int(m),int(sid[t]))
        if key not in grams:
            grams[key]=[np.zeros((z.shape[1],z.shape[1])),np.zeros((z.shape[1],y.shape[1])),0]
        grams[key][0]+=z.T@z/len(z)
        grams[key][1]+=z.T@y/len(z)
        grams[key][2]+=1
    return sid,grams


def models(db,rich=True,half_life=3.,ridge=.12,mix=.7,history=None,trace=True):
    sid,grams=history if history is not None else collect_moments(db,rich)
    result={name:np.full((db.n,len(TARGETS)),np.nan,dtype='f4') for name in ['special','pooled']}
    for year in range(db.first,db.year[-1]+1):
        sets={}
        for state in [-1,0,1,2]:
            terms=[(2**(-(year-1-m)/half_life),v) for (m,s),v in grams.items() if m<year and (s==state or state<0)]
            assert terms
            sets[state]=[sum(w*v[j] for w,v in terms) for j in range(3)]
        co={}
        def solve(gram,vec):
            return np.linalg.solve(gram+np.eye(len(gram))*ridge*np.trace(gram)/len(gram),vec)
        all_a,all_b,n=sets[-1]
        pooled=solve(all_a,all_b)
        for state in (0,1,2):
            a,b,count=sets[state]
            weight=mix*n/count
            co[state]=solve(weight*a+(1-mix)*all_a,weight*b+(1-mix)*all_b)
        for t in np.flatnonzero(db.year==year):
            sl=db.sl(t)
            x=design(db.z[sl].astype(float),rich)
            result['special'][sl]=x@co[sid[t]]
            result['pooled'][sl]=x@pooled
        if trace:emit('rSpecialFit',year=year,rich=int(rich),
             through=max(k[0] for k in grams if k[0]<year),stateWeight=[sets[i][2] for i in (0,1,2)])
    return result


def rankers(db,fits):
    out={}
    h=normalize(db,db.windows['H3'])
    for key,arr in fits.items():
        v=normalize(db,arr)
        for j,name in enumerate(TARGETS):
            out[key+'_'+name]=v[:,j]
        stable=v[:,1:4].mean(1)
        out[key+'_center']=stable
        out[key+'_mix']=.5*h+.5*stable
    return out


def study(db):
    truncate(db)
    scores=train(db)
    audit(db)
    a,b=db.breadth.T
    cold=regimes(db)==0
    fast=(a>=.5)&(a>b)
    for rich in (True,False):
        fits=models(db,rich=rich)
        zmap=rankers(db,fits)
        if rich:zmap.update(scores)
        spec={key:{} for key in ['cold','trend','dual','warm','guard','normal']}
        for name,z in zmap.items():
            rows=top(db,z)
            safe=low_atr(db,rows)
            spec['cold'][name]=Strategy(allow(rows,cold))
            spec['trend'][name]=Strategy(allow(rows,db.allowed&~cold))
            spec['dual'][name]=Strategy(allow(rows,db.allowed|cold))
            spec['warm'][name]=Strategy(allow(rows,cold|fast))
            spec['guard'][name]=Strategy(allow(safe,cold|fast))
            spec['normal'][name]=Strategy(allow(rows,db.allowed))
        for group,items in spec.items():
            development(db,('joint' if rich else 'solo')+'_'+group,items)
