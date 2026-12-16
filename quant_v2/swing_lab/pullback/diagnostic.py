"""Secondary tests. A tally of recoveries after a stop is never a trading rule."""
from dataclasses import replace
import numpy as np

from ..data import SEG,O,C,H,L,VOL
from ..evaluate import emit
from ..shortlist import prepare
from .events import find,confirm
from .metrics import describe,blocks
from .outcomes import play,PRIMARY,STOP
from .report import STRESS


def fixed_support(db,e):
    now = db.tape[db.lut[e.t,e.sid],C]
    recent = db.tape[db.lut[e.t[:,None]+np.arange(-2,1),e.sid[:,None]],L].min(1)
    return recent-.30*db.x[e.ix,32]*now


def paths(db,e,out,window,period,kind):
    """Identify later re-attainment strictly AFTER the stop session.
    Once a segment ends, subsequent bars cannot rescue the original trade.
    """
    stop = window & (out.reason==STOP)
    held = window & out.fill
    t,k = e.t,e.sid
    first = db.tape[db.lut[np.minimum(db.days-1,t+1),k]]
    top = first[:,O]*out.target
    active = held.copy()
    recovery = np.zeros(len(e),bool)
    lows = np.full(len(e),np.inf)
    for h in range(1,11):
        day = t+h
        q = db.tape[db.lut[np.minimum(day,db.days-1),k]]
        active &= (q[:,SEG]==first[:,SEG])
        later = active & stop & (day>out.end)
        lows = np.minimum(lows,np.where(later,q[:,L]/np.maximum(first[:,O],1.e-8)-1.,np.inf))
        recovery |= later & ((q[:,H]>=top*(1+PRIMARY.through)-1.e-8) | (q[:,O]>=top-1.e-8))
    much = stop & (lows<=-.08)
    deep = stop & (lows<=-.12)
    s = out.days[stop]
    emit('pbAfter',mode=kind,period=period,n=held.sum(),stops=stop.sum(),first=(s==1).sum(),
         early=(s<=3).sum(),later=recovery.sum(),same=(out.tie & stop).sum(),
         still8=much.sum(),still12=deep.sum(),both8=(much&recovery).sum(),
         afterGap=(out.gap&stop).sum(),loss=100*out.net[stop].mean())


def groups(db,e,top):
    x = db.x[e.ix]
    z = db.z[e.ix]
    now = db.tape[db.lut[e.t,e.sid],C]
    close = db.tape[db.lut[e.t[:,None]+np.arange(-19,1),e.sid[:,None]],C]
    vol = db.tape[db.lut[e.t[:,None]+np.arange(-19,1),e.sid[:,None]],VOL]
    ma10 = close[:,-10:].mean(1)
    slow = (x[:,22]>0)&(x[:,23]>0)&(x[:,20]>0)
    lead = slow & (x[:,24]>=-.15) & (z[:,3]>.5)
    contracted = vol[:,-2:].mean(1)<.6*vol[:,:-2].mean(1)
    quiet = (x[:,32]<.04)&contracted
    old = (db.breadth[e.t-1,0]<.20)
    breadth = db.breadth[e.t,0]
    market = db.allowed[e.t]
    lag = (db.breadth[e.t[:,None]+np.arange(-5,0),0].min(1)<.2)
    rank = np.zeros(len(e))
    for d in np.unique(e.t):
        if db.year[d]<2016:
            continue
        ix = np.flatnonzero(e.t==d)
        sl = db.sl(d)
        ranks = np.argsort(np.argsort(db.base[sl],kind='stable'),kind='stable')
        rank[ix] = (ranks[e.ix[ix]-sl.start]+.5)/len(ranks)
    body = x[:,38]>0
    return dict(all=np.ones(len(e),bool),trend=slow,leader=lead,leadDry=lead&contracted,
                newHigh=x[:,24]>=-.08,waitVolume=contracted,silent=quiet,
                ma10=np.abs(now/ma10-1.)<=.015,ma20=np.abs(x[:,20])<=.015,
                support=slow&contracted&(np.abs(now/ma10-1.)<=.025),
                lowAtr=x[:,32]<.035,mediumAtr=(x[:,32]>=.035)&(x[:,32]<.05),
                highAtr=x[:,32]>=.05,turn=body&(x[:,39]>.5),near=(now/e.peak>=.95),
                far=(now/e.peak<.92),shock=breadth<.15,
                turnMarket=old&(breadth>db.breadth[e.t-1,0]+.1),
                recover5=lag & market,hot=breadth>.8,
                bTop=np.isin(e.ix,np.array([i for row in top for i in row],int)),
                bDecile=(rank>.9)&market,bQuartile=(rank>.75)&market,bLow=(rank<=.25)&market,
                noGate=(rank>.9),bLeader=(rank>.75)&lead&market)


def contrast(db,e,base,new,window,case,period):
    joint = window & base.fill & new.fill
    a,b = base.net[joint],new.net[joint]
    emit('pbChanged',period=period,case=case,n=len(a),kept=np.isclose(a,b).sum(),
         helped=(b>a+1e-8).sum(),hurt=(b<a-1e-8).sum(),
         cutWin=((a>0)&(b<=0)).sum(),saveLoss=((a<=0)&(b>0)).sum(),
         saved=100*np.maximum(0,b-a).mean(),given=100*np.maximum(0,a-b).mean(),
         diff=100*(b-a).mean(),worst=100*(b-a).min())


def study(db):
    top = prepare(db)
    first = find(db)
    for tag,e in [('dip',first),('confirm',confirm(db,first))]:
        raw = play(db,e)
        data = groups(db,e,top)
        peak = play(db,e,STRESS['peak'])
        support = fixed_support(db,e)
        levels = {'base':raw,'peak':peak,'support':play(db,e,support=support)}
        for name in ('stop3','stop5','stop6','stop8','close','fix8'):
            levels[name] = play(db,e,STRESS[name])
        for x in (0,-.01,-.02,-.03,-.04,-.05,-.07):
            levels['cap'+str(round(100*x))] = play(db,e,replace(PRIMARY,cap=x))
        for mode,s,g in [('s3g6',.03,.06),('s4g6',.04,.06),('s4g4',.04,.04),
                         ('s3g4',.03,.04),('s5g8',.05,.08),('s6g10',.06,.10)]:
            levels[mode] = play(db,e,replace(PRIMARY,stop=s,gain=g,reclaim=False))
        for period,span in [('dev',(2016,2023)),('test',(2024,2026))]:
            a,b = db.span(*span)
            window = (e.t>=a)&(e.t+10<=b)
            paths(db,e,raw,window,period,tag)
            for name,out in levels.items():
                if tag=='dip' and name in ('stop3','stop5','stop6','stop8','support','close'):
                    contrast(db,e,raw,out,window,name,period)
                emit('pbStructure',group=tag,period=period,case=name,**describe(out,window),
                     **blocks(e,out,window,(a,b),20))
            for name,mask in data.items():
                pick = mask&window
                if not (pick & raw.fill).any():
                    continue
                ii = pick & peak.fill
                now = db.tape[db.lut[e.t[ii]+1,e.sid[ii]],O]
                emit('pbPattern',group=tag,period=period,case=name,
                     near=100*peak.hit[ii].mean(),peakEv=100*peak.net[ii].mean(),
                     above=(now>=e.peak[ii]).sum(),**describe(raw,pick),
                     **blocks(e,raw,pick,(a,b),20))
