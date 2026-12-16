"""Forecast penetration and profit separately, with no post-signal features."""
from dataclasses import replace
import numpy as np
from ..data import HOLD,SEG,C,O,H,L
from ..shortlist import prepare
from ..stages import low_atr
from ..evaluate import emit
from ..pullback.metrics import auc
from ..rebuild.validation import circular_sum
from .opportunity import labels
from .bplace import stop,flatix
from .router import design,ridge
from .orders import Bid
from .ledger import feed,original,compare
from .statistics import period


def logit(train,y,test):
    avg=train.mean(axis=0)
    sd=np.maximum(train.std(axis=0),1.e-8)
    def scale(x):
        return np.column_stack([np.ones(len(x)),np.clip((x-avg)/sd,-4.,4.)])
    def prob(z):
        return 1./(1.+np.exp(-np.clip(z,-20,20)))
    x=scale(train)
    w=np.zeros(x.shape[1])
    regular=np.full(len(w),len(x)*.04)
    regular[0]=0.
    for _ in range(12):
        p=prob(x@w)
        grad=x.T@(p-y)+w*regular
        h=x.T@(x*(p*(1-p))[:,None])+np.diag(regular)
        step=np.linalg.solve(h,grad)
        w-=step
        if np.max(abs(step))<1.e-7:break
    return prob(scale(test)@w)


def historybits(db,ix):
    t=db.t[ix]
    ix0=db.lut[t[:,None]+np.arange(-60,1),db.sid[ix,None]]
    segment=db.tape[ix0,SEG]
    assert np.all(segment==segment[:,-1:])
    c,o,h,l=(db.tape[ix0,k] for k in (C,O,H,L))
    up=h[:,1:]/c[:,:-1]
    gap=o[:,1:]/c[:,:-1]
    back=l[:,1:]/c[:,:-1]
    return np.column_stack([(z[:,-j:]).mean(1) for z in
            (up>=1.01,up>=1.02,gap>1.01,back<=.98,up-gap,up-back) for j in (5,20,60)])


def predict(db,u,input_):
    t=u.t
    names=('prob','positive','expected','value','baseFill','baseWin')
    out={name:np.zeros(len(t)) for name in names}
    for year in range(2020,2027):
        first=np.searchsorted(db.dates,str(year)+'0101')
        train=t+HOLD<first
        fired=train&u.fill
        test=db.year[t]==year
        assert fired.sum()>250 and train.sum()>500
        x=input_[test]
        out['prob'][test]=logit(input_[train],u.fill[train].astype(float),x)
        out['positive'][test]=logit(input_[fired],(u.gain[fired]>0).astype(float),x)
        out['expected'][test]=ridge(input_[fired],u.gain[fired],x)
        out['value'][test]=ridge(input_[train],u.gain[train],x)
        out['baseFill'][test]=u.fill[train].mean()
        out['baseWin'][test]=(u.gain[fired]>0).mean()
    return out


def evaluate(db,u,r,tag):
    for p in ('since','prior','test','follow'):
        a,b=period(db,p)
        mature=(u.t>=a)&(u.t+HOLD<=b)
        for k in ('prob','positive'):
            flag=k=='prob'
            z=mature if flag else mature&u.fill
            t=u.t[z]
            y=u.fill[z] if flag else (u.gain[z]>0)
            score=r[k][z]
            base=r['baseFill' if flag else 'baseWin'][z]
            sq=(score-y)**2
            null=(base-y)**2
            daily=np.zeros((b+1-a,2))
            np.add.at(daily,t-a,np.column_stack([null-sq,np.ones(len(t))]))
            draw=circular_sum(daily,60,3000,8471)
            mask=draw[:,1]>0
            emit('rsForecast',group=tag,mode=k,period=p,n=len(t),auc=auc(y,score),
                 predicted=score.mean()*100,actual=y.mean()*100,variance=sq.mean(),base=null.mean(),
                 skill=(null-sq).mean(),ci60=np.percentile(draw[mask,0]/draw[mask,1],[2.5,97.5]))
            bucket=np.digitize(score,[.25,.35,.45,.55,.65])
            for j in range(6):
                m=bucket==j
                if m.sum()<10:continue
                fired=u.fill[z][m]
                gain=u.gain[z][m]
                emit('rsBucket',group=tag,mode=k,period=p,bin=j,n=m.sum(),days=len(np.unique(t[m])),
                     pred=score[m].mean()*100,actual=100*y[m].mean(),
                     win=100*(gain[fired]>0).mean() if fired.sum()>=10 else None,
                     ev=100*gain[fired].mean() if fired.sum()>=10 else None,order=gain.mean()*100)


def study(db):
    rows=low_atr(db,prepare(db))
    ix=flatix(rows)
    source=stop(db,ix,Bid('plus1'),tag='B')
    y=labels(db,source,ix)
    values=design(db,ix,rows)
    small=values['simple']
    rich=np.column_stack((values['full'],historybits(db,ix)))
    table={'B':[original(db,rows)],'one':[source],'one3':[replace(source,daily=3)]}
    for tag,x in [('simple',small),('rich',rich)]:
        out=predict(db,y,x)
        evaluate(db,y,out,tag)
        for name in ('prob','positive','expected','value'):
            s=feed(db,source.y,tag='B',sort=-out[name],classic=source.classic)
            table[tag+name]=[s]
            table[tag+name+'3']=[replace(s,daily=3)]
        for k,take in [('win55',out['positive']>=.55),('pos',out['value']>0)]:
            table[tag+k]=[feed(db,source.y,tag='B',mask=take,classic=source.classic)]
    compare(db,table,('since','prior','test','follow'),'prediction',group='eight',control='one',
            pairs=[('richprob3','one3'),('richpositive3','one3'),('richvalue3','one3')])
