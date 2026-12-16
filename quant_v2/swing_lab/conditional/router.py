"""Do prior-year data help choose opening versus breakout for each offer?"""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.book import TESTS
from ..data import HOLD
from .opportunity import labels
from .bplace import stop,flatix
from .ledger import original,compare,simulate
from .statistics import period
from .orders import Bid
from .features import features
from .breadth import market
from .combination import recovery


def design(db,ix,rows):
    t=db.t[ix]
    rank=np.array([k/len(row) for row in rows for k in range(len(row))])
    breadth=db.breadth[t]
    x=np.column_stack((rank,db.base[ix],breadth,breadth-db.breadth[t-5],
                       db.x[ix][:,[0,1,2,20,32,39,40,44]]))
    # Inputs are prices and ranks on or before this close. No labels.
    y=np.column_stack((x,db.z[ix],db.z[ix]*db.breadth[t,:1]))
    assert np.isfinite(y).all()
    return {'simple':x,'full':y}


def ridge(train,target,test,penalty=.25):
    avg=train.mean(0)
    sd=train.std(0)
    sd[sd<1.e-8]=1.
    def scale(a):return np.clip((a-avg)/sd,-3.,3.)
    x=scale(train)
    mu=target.mean(axis=0)
    model=np.linalg.solve(x.T@x+len(x)*penalty*np.eye(x.shape[1]),x.T@(target-mu))
    return scale(test)@model+mu


def annual(db,t,inputs,target):
    results={k:np.full_like(target,np.nan,dtype=float) for k in inputs}
    folds=[]
    for y in range(2020,2027):
        a=np.searchsorted(db.dates,str(y)+'0101')
        train=t+HOLD<a
        test=db.year[t]==y
        if not test.any():continue
        if train.sum()<300:raise ValueError('insufficient prior history')
        assert t[train].max()+HOLD<t[test].min()
        for name,x in inputs.items():
            results[name][test]=ridge(x[train],target[train],x[test])
        folds.append(dict(year=y,n=train.sum(),test=test.sum(),maturity=db.dates[t[train].max()+HOLD],
                          cutoff=db.dates[a]))
    return results,folds


def learn(db,rows,tag):
    ix=flatix(rows)
    t=db.t[ix]
    baseline=original(db,rows)
    bid=stop(db,ix)
    touch=stop(db,ix,Bid('plus1',proof='touch'))
    opened=labels(db,baseline,ix)
    rise=labels(db,bid,ix)
    alt=labels(db,touch,ix)
    diff=rise.gain-opened.gain
    # Both labels include missed orders as zero. The second guards against
    # selecting only fills that move beyond the threshold.
    target=np.column_stack((diff,alt.gain-opened.gain))
    result,checks=annual(db,t,design(db,ix,rows),target)
    for q in checks:emit('rsLearn',group=tag,**q)
    plans={}
    for k,score in result.items():
        plans[k]=score[:,0]>0
        plans[k+'Touch']=score[:,1]>0
        plans[k+'Margin']=score[:,0]>.002
        plans[k+'Both']=(score>0).all(1)
        plans[k+'Day']=np.zeros(len(t),bool)
        sums=np.bincount(t,weights=score[:,0],minlength=db.days)
        n=np.bincount(t,minlength=db.days)
        plans[k+'Day']=(sums[t]/n[t])>0
        for p in ('prior','since','test','follow'):
            a,b=period(db,p)
            sel=(t>=a)&(t+HOLD<=b)
            assert np.isfinite(score[sel]).all()
            for j,v in enumerate((diff,target[:,1])):
                r=score[sel,j]
                actual=v[sel]
                active=r>0
                emit('rsPolicy',group=tag,period=p,mode=k,fill=['through','touch'][j],n=sel.sum(),
                     share=active.mean()*100,chosen=(active*actual).mean()*100,constant=actual.mean()*100,
                     on=actual[active].mean()*100 if active.sum()>=10 else None,
                     off=actual[~active].mean()*100 if (~active).sum()>=10 else None,
                     corr=np.corrcoef(actual,r)[0,1])
    return ix,plans


def study(db):
    f=features(db)
    v=market(db,f,f.rsi5)
    rsi_ix=np.flatnonzero(f.only&f.rsi5)
    top=prepare(db)
    for tag,rows in [('eight',low_atr(db,top)),('ten',top)]:
        ix,plans=learn(db,rows,tag)
        for style,terms in [('regular',TESTS['strict']),('hard',TESTS['capped'])]:
            primary=original(db,rows,classic=terms)
            s=stop(db,ix,Bid('plus1',slip=terms.costs.slip,cross=terms.costs.through),terms,tag='B')
            assert sum(map(len,s.queue))==len(ix)
            add=recovery(db,f,v,rsi_ix,style)['ten']
            book={'B':[primary],'one':[s],'BPlus':[primary,add],'onePlus':[s,add]}
            for name,take in plans.items():
                policy=replace(s,auction=~take)
                book[name]=[policy]
                if name in ('simple','full','simpleBoth','fullBoth'):book[name+'Plus']=[policy,add]
            compare(db,book,('prior','test','since','follow'),'router',group=tag+style,control='one',
                    pairs=[('simple','B'),('full','B'),('simplePlus','onePlus'),('fullPlus','onePlus')],
                    ci=(tag=='eight' and style=='regular'))
