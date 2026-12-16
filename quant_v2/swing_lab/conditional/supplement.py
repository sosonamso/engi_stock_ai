"""Does a small RSI sleeve add anything when B abstains? Comparisons share cash."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.book import TESTS
from ..rebuild.validation import monthly,circular_sum
from .features import features
from .orders import Bid,execute
from .outcome import play
from .statistics import period,audit
from .ledger import feed,original,compare,simulate
from .breadth import market,REC,NORMAL,HARD,PERIODS,ATOPEN


def scenario(db,f,ix,flat,tag):
    ref=feed(db,flat,sort=-f.value[ix],flat=.004)
    orders={}
    for cap in (.05,.06,.08,.10):
        orders['value'+str(int(cap*100))]=[replace(ref,cap=cap)]
        orders['turn'+str(int(cap*100))]=[feed(db,flat,sort=-f.turn[ix],flat=.004,cap=cap)]
    for n in (1,2,3,5):
        orders['daily'+str(n)]=[replace(ref,daily=n)]
    compare(db,orders,('hist','test'),'rsiScale',group=tag,ci=False,auction_sizing=True,participation=0.)


def pressure(db,info,controls,treatment,label):
    """Fixed cross-account calendar effects after excluding best return months."""
    for p in ('all','hist','test','follow'):
        a,b=span=period(db,p)
        first=simulate(db,controls,span)
        second=simulate(db,treatment,span)
        u,v=[np.diff(np.log(np.r_[1.,monthly(db,r)])) for r in (first,second)]
        gap=v-u
        keep=np.argsort(gap)
        out={}
        for k in (1,3,5):
            order=keep[:-k]
            out['ex'+str(k)]=100*np.expm1(np.array([u[order].sum(),v[order].sum()]))
        t=np.array([db.dates[j][:4] for j in range(a,b+1)])
        ar,br=np.log1p(first.series()),np.log1p(second.series())
        leave=[]
        for year in np.unique(t):
            m=t!=year
            if m.sum()<100:continue
            leave.append(100*(np.exp(br[m].sum())-np.exp(ar[m].sum())))
        emit('rsStress',period=p,mode=label,**info,months=len(gap),ahead=(gap>1.e-10).sum(),
             behind=(gap< -1.e-10).sum(),cofall=((v<u)&(u<0)).sum(),down=(u<0).sum(),
             leave=leave,base=100*np.expm1(u.sum()),changed=100*np.expm1(v.sum()),**out)


def contrast(db,f,flag,v):
    # Calendar controls use only known prices. No trading today's close.
    t=db.t
    off=~db.allowed
    active=f.only&v.shock[t]&off[t]
    ix=np.flatnonzero(active)
    x=execute(db,ix,Bid('open'))
    y=play(db,x,NORMAL)
    lines={'signal':flag[ix],'other':~flag[ix],'uptrend':(~flag&f.pos200)[ix],
           'below':(~flag&~f.pos200)[ix],
           'ibs':f.ibs[ix],'all':np.ones(len(ix),bool)}
    for p in PERIODS:
        a,b=span=period(db,p)
        sel=(y.t>=a)&(y.t+10<=b)
        amounts=[]
        for k,m in lines.items():
            g=m&sel
            n=np.bincount(y.t[g]-a,minlength=b+1-a)
            total=np.bincount(y.t[g]-a,y.net[g]*100,minlength=b+1-a)
            amounts.append(np.where(n>0,total/np.maximum(n,1.),np.nan))
        first=amounts[0]
        for k,w in zip(lines,amounts):
            both=np.isfinite(first)&np.isfinite(w)
            if both.sum()<10:continue
            diff=np.where(both,first-w,0.)
            meta={}
            for length in (20,60):
                z=circular_sum(np.column_stack([diff,both]),length,3000,43724+length)
                hit=z[:,1]>0
                if hit.mean()>.95:meta['ci'+str(length)]=np.percentile(z[hit,0]/z[hit,1],[2.5,97.5])
            emit('rsPanic',period=p,group=k,days=both.sum(),signal=first[both].mean(),
                 control=w[both].mean(),delta=diff[both].mean(),**meta)
    return {k:[feed(db,y,mask=m,sort=-f.value[ix])] for k,m in lines.items()}


def sleeves(db,f,ix,v,y,tag):
    t=db.t[ix]
    risk=~db.allowed
    order=-f.value[ix]
    def make(signal,**kw):
        return feed(db,y,tag='rsi',mask=signal[t],sort=order,**kw)
    modes={}
    for k,m in [('off',risk),('five',v.shock),('ten',v.upper),('fiveOff',v.shock&risk),
                ('tenOff',v.upper&risk),('tailOff',v.top&risk),('otherOff',(v.other>=.05)&risk),
                ('eightOff',(v.rate>=.08)&risk),('twelveOff',(v.rate>=.12)&risk)]:
        modes[k]=make(m)
    for name in ('fiveOff','tenOff','tailOff'):
        item=modes[name]
        modes[name+'Small']=replace(item,cap=.05,seats=2,daily=2)
        modes[name+'Scale']=replace(item,daily=3)
    if tag=='regular':
        modes['fiveLow']=feed(db,y,tag='rsi',mask=(risk&v.shock)[t],sort=db.x[ix,32])
        modes['tenMedian']=feed(db,y,tag='rsi',mask=(risk&v.upper)[t],sort=-f.turn[ix])
    return modes


def study(db):
    f=features(db)
    v=market(db,f,f.rsi5)
    ix=np.flatnonzero(f.only&f.rsi5)
    flat=play(db,execute(db,ix,ATOPEN),REC)
    scenario(db,f,ix,flat,'rsi5')
    control=contrast(db,f,f.rsi5,v)
    compare(db,control,PERIODS,'panic',control='signal')
    rows=prepare(db)
    assert not any(r for r,ok in zip(rows,db.allowed) if not ok)
    low=low_atr(db,rows)
    for tag,bid,exit_,terms in [
            ('regular',Bid('open'),NORMAL,TESTS['strict']),
            ('hard',Bid('open',slip=.002),HARD,TESTS['capped'])]:
        y=play(db,execute(db,ix,bid),exit_)
        overlay=sleeves(db,f,ix,v,y,tag)
        compare(db,{k:[j] for k,j in overlay.items()},PERIODS,'alone',group=tag,control='fiveOff',
                ci=tag=='regular',curve=('fiveOff','tenOff','fiveOffSmall','tenOffSmall'))
        for label,universe in (('ten',rows),('eight',low)):
            base=original(db,universe,classic=terms)
            key=label+tag
            book={'B':[base]}
            for k,v2 in overlay.items():
                if k not in ('five','ten','off'):book[k]=[base,v2]
            if tag=='regular':
                for name,ref in control.items():
                    if name in ('other','uptrend','all'):book[name]=[base,ref[0]]
            compare(db,book,PERIODS,'mixRsi',group=key,control='B',
                    curve=('B','fiveOff','tenOff','fiveOffSmall','tenOffSmall','fiveOffScale'))
            if label=='eight':
                for k in ('fiveOffSmall','tenOffSmall','fiveOff','tenOff','fiveOffScale'):
                    pressure(db,dict(study='mixRsi',group=key),book['B'],book[k],k)
