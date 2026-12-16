"""Falsification and concentration of the unusual daily-image top ten."""
import numpy as np
from dataclasses import replace
from ..data import C
from ..evaluate import emit
from ..lead.signals import leadership,percentiles
from ..rebuild.validation import circular_sum
from .market import Frames,project,REPEAT,rank_corr
from .universe import prepare,frame
from .bars import calendar
from .walk import SPANS
from .measure import band

BANDS=('first5','first10','first20','first50','decile','next10','next30','last10')


def neutral(score,x):
    a=np.column_stack([percentiles(col)-.5 for col in x.T])
    y=percentiles(score)-.5
    return y-a@np.linalg.solve(a.T@a+np.eye(a.shape[1])*1e-5,a.T@y)


def shuffled(e,target,eligible):
    perm=target.copy()
    rng=np.random.default_rng(959731)
    for t,start,n in zip(*np.unique(e.t,return_index=True,return_counts=True)):
        ix=np.arange(start,start+n)
        q=ix[eligible[ix]]
        perm[q]=target[rng.permutation(q)]
    return perm


def sums_by_name(sid,r):
    names,q,cnt=np.unique(sid,return_inverse=True,return_counts=True)
    k=len(names)
    y=np.bincount(q,weights=r)
    high=y.argsort()[-5:]
    rng=np.random.default_rng(k+8927)
    # Repeated nominations of a stock always stay together.
    idx=rng.integers(k,size=(3000,k))
    draws=y[idx].sum(1)/cnt[idx].sum(1)
    return dict(symbols=k,maxRepeat=cnt.max(),topFivePct=100*np.sort(cnt)[-5:].sum()/len(r),
                exTop=(r.sum()-y[high].sum())/max(1,len(r)-cnt[high].sum()),
                issuer=np.percentile(draws,[2.5,97.5]))


def metrics(db,u,table,period,span):
    e=u.e
    a,b=span
    dates=np.unique(e.t[(e.t>=a)&(e.t+20<=b)])
    fill,net,hard,_=u.cost[20]
    mom=e.peak/db.tape[db.lut[e.t-63,e.sid],C]-1.
    names=list(table)+['neutral']
    data=[]
    ratios=[]
    weights=[]
    extremes=[]
    for t in dates:
        ix=np.arange(*np.searchsorted(e.t,[t,t+1]))
        z=e.ix[ix]
        controls=np.column_stack([db.x[z][:,[2,3,20,21,32,44]],mom[ix]])
        value={k:v[ix] for k,v in table.items()}
        value['neutral']=neutral(value['dayImage'],controls)
        d=[]
        profile=[]
        positions=[]
        center=[]
        for name,q in value.items():
            order=np.lexsort((-db.x[z,44],-q))
            assert len(order)>=60 and np.isfinite(q).all()
            pieces=(order[:5],order[:10],order[:20],order[:50],order[:len(order)//10],
                    order[10:20],order[20:50],order[-10:])
            d.append([(net[ix[g]].mean()-net[ix].mean())*100 for g in pieces])
            chosen=ix[pieces[1]]
            profile.append([100*net[chosen].mean(),100*hard[chosen].mean(),
                     100*fill[chosen].mean(),100*(net[chosen]>0).mean(),
                     100*(hard[chosen].mean()-hard[ix].mean()),
                     100*db.x[e.ix[chosen],32].mean(),db.z[e.ix[chosen],44].mean(),
                     100*mom[chosen].mean(),rank_corr(q[fill[ix]],net[ix][fill[ix]])])
            positions.append(e.sid[chosen])
            center.append(100*(net[chosen]-net[ix].mean()))
        data.append(d)
        ratios.append(profile)
        weights.append(positions)
        extremes.append(center)
    n=len(dates)
    x=np.stack(data)
    y=np.stack(ratios)
    z=np.stack(weights)
    gain=np.stack(extremes)
    paired=x.mean(0)
    profile=y.mean(0)
    for j,key in enumerate(names):
        r=profile[j]
        points=x[:,j,1]
        emit('mxRankStress',period=period,mode=key,dates=n,ten=r[0],hard=r[1],fill=r[2],
             win=r[3],hardGap=r[4],atr=r[5],liquidity=r[6],momentum=r[7],ic=r[8],premium=points.mean(),
             median=np.median(points),worst=points.min(),best=points.max(),above=(points>0).sum(),
             leave3=np.sort(points)[:-3].mean(),**sums_by_name(z[:,j].ravel(),gain[:,j].ravel()))
    for block in (3,6):
        draw=circular_sum(x.reshape(n,-1),block,4000,4917+a+block).reshape(-1,*paired.shape)/n
        interval=np.percentile(draw,[2.5,97.5],axis=0)
        joint,_=band(draw,paired)
        for j,k in enumerate(names):
            emit('mxBands',period=period,mode=k,block=block,values=paired[j],
                 interval=interval[:,j,:],family=joint[:,j,:])
        for comparison in ('dayImage','scramble','low'):
            j=names.index(comparison)
            point=paired[:,1]-paired[j,1]
            sims=draw[:,:,1]-draw[:,j:j+1,1]
            family,single=band(sims,point)
            for i,k in enumerate(names):
                emit('mxAblate',mode=k,control=comparison,period=period,block=block,diff=point[i],
                     joint=family[:,i],marginal=single[:,i])


def study(db):
    c=calendar(db.dates)
    e=frame(db,leadership(db))
    paths,active,y=prepare(db,e)
    u=Frames(e,np.ones(len(e),bool),paths,y,active,c)
    original=project(db,u,'dayImage','daily','image')
    repeat=project(db,u,'repeat','daily','image',seeds=REPEAT)
    seeds=np.column_stack([original,repeat])
    values={'dayImage':original.mean(1),'repeat':repeat.mean(1),'ensemble':seeds.mean(1),
            **{f'seed{j+1}':v for j,v in enumerate(seeds.T)}}
    for key in ('price','volume','scramble'):
        values[key]=project(db,u,key,'daily',key).mean(1)
    placebo=replace(u,target=shuffled(e,y,active))
    values['placebo']=project(db,placebo,'placebo','daily','image').mean(1)
    values['low']=-db.x[e.ix,32]
    for p,years in SPANS.items():
        metrics(db,u,values,p,db.span(*years))
