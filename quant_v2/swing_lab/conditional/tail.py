"""Audit the post-observed upper bin of the annual crossing model."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..data import HOLD
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.validation import circular_sum
from .opportunity import labels
from .router import design
from .bplace import flatix,stop
from .prediction import predict,historybits
from .ledger import feed,compare,original
from .statistics import period
from .orders import Bid

PER=('since','prior','test','follow','middle','before26','recent25')


def cluster(db,y,other,control,score,take,tag,p,rule):
    a,b=period(db,p)
    q=(y.t>=a)&(y.t+HOLD<=b)
    all_=q&take
    good=all_&y.fill
    m=good.sum()
    n=all_.sum()
    if n<1:return
    t=y.t
    packet=dict(mode=tag,period=p,rule=rule,n=m,offers=n,days=len(np.unique(t[good])),
                names=len(np.unique(db.sid[y.ix[good]])))
    if m<10:
        emit('rsTail',**packet)
        return
    arr=np.zeros((b-a+1,8))
    np.add.at(arr,t[q]-a,np.column_stack((100*y.gain[q]*take[q],good[q],take[q],100*other.gain[q]*take[q],
              100*y.gain[q]*~take[q],~take[q],100*control.gain[q]*take[q],
              y.fill[q]&~take[q])))
    r=y.gain[good]*100
    used=arr[:,1]>0
    dates=arr[:,2]>0
    dayavg=arr[used,0]/arr[used,1]
    year=db.year[t[good]]
    total=np.bincount(year-year.min())
    d=arr.sum(0)
    packet.update(ev=r.mean(),order=d[0]/n,open=d[3]/n,touch=d[6]/n,win=100*(r>0).mean(),
                  median=np.median(r),filled=100.*m/n,prob=100*score[all_].mean(),
                  heavy=arr[:,1].max(),yearMax=total.max(),clusters=(np.diff(np.r_[0,dates].astype(int))>0).sum(),
                  daily=dayavg.mean(),largest=100*total.max()/m,other=d[4]/max(1,d[5]))
    for block in (20,60):
        boot=circular_sum(arr,block,4000,7501+block)
        valid=boot[:,1]>0
        if valid.mean()>.90:
            values=boot[valid,:]
            packet['ci'+str(block)]=np.percentile(values[:,0]/values[:,1],[2.5,97.5])
            packet['delta'+str(block)]=np.percentile((values[:,0]-values[:,3])/values[:,2],[2.5,97.5])
    # Largest contribution, not a threshold fitted on future returns.
    for periodSize,k in ((1,'d'),(20,'m')):
        series=np.add.reduceat(arr,np.arange(0,len(arr),periodSize),axis=0)
        ordered=series[np.argsort(-series[:,0])]
        for cut in (1,3,5):
            sums=ordered[cut:].sum(0)
            if sums[1]>=10:packet['no'+k+str(cut)]=sums[0]/sums[1]
    comparison=dates&(arr[:,5]>0)
    if comparison.sum()>=10:
        z=arr[comparison]
        packet['matchDays']=len(z)
        packet['matched']=np.mean(z[:,0]/z[:,2]-z[:,4]/z[:,5])
        change=np.zeros((len(arr),2))
        change[comparison]=np.column_stack((z[:,0]/z[:,2]-z[:,4]/z[:,5],np.ones(len(z))))
        sims=circular_sum(change,60,3000,58291)
        ok=sims[:,1]>0
        if ok.mean()>.90:packet['matchCI']=np.percentile(sims[ok,0]/sims[ok,1],[2.5,97.5])
    emit('rsTail',**packet)


def study(db):
    rows=low_atr(db,prepare(db))
    ix=flatix(rows)
    s=stop(db,ix)
    ref=original(db,rows)
    touch=stop(db,ix,Bid('plus1',proof='touch'))
    y=labels(db,s,ix)
    z=labels(db,ref,ix)
    other=labels(db,touch,ix)
    x=design(db,ix,rows)
    for tag,v in [('rich',np.column_stack((x['full'],historybits(db,ix)))),('simple',x['simple'])]:
        score=predict(db,y,v)['prob']
        cases={'B':[ref],'one':[s]}
        for pct in (55,60,65,70,75):
            use=score>=pct/100.
            label='p'+str(pct)
            for p in PER:cluster(db,y,z,other,score,use,tag,p,label)
            if pct not in (60,65,70):continue
            filtered=[[q for q in row if use[q]] for row in s.queue]
            small=replace(s,queue=filtered)
            cases[label+'Only']=[small]
            cases[label+'Touch']=[replace(touch,queue=filtered)]
            cases[label+'Auction']=[replace(small,auction=np.ones(len(ix),bool))]
            cases[label+'Open']=[replace(s,auction=use)]
            if pct==65:
                rank=[sorted(row,key=lambda j:not use[j]) for row in s.queue]
                cases[label+'First']=[replace(s,queue=rank)]
        compare(db,cases,('since','prior','test','middle','follow'),'tail',group=tag,control='one')
