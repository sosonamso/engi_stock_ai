"""Growth filings: matched returns, tail deletion, longer waits, funding."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..lead.releases import WIDTH,ordinal
from ..lead.earnings import indicators
from ..rebuild.validation import circular_sum
from ..shortlist import prepare
from ..stages import low_atr
from .community import ATOPEN,REFERENCE
from .features import features
from .statistics import period,audit
from .orders import execute,Bid
from .outcome import play,SLOW,Exit
from .ledger import feed,original,compare

PER=('reports','test','follow','flow')
TIME=Exit(hold=20,risk=1.,gain=10.)


def matched(db,ix,flag,f,board=False,nearest=False):
    """All disclosure peers, board matched or one closest by observed risk/liquidity.
    Reuse of another disclosure as a reference is allowed. Calendar resampling
    keeps repeated comparisons to a single company in the same day block.
    """
    days=db.t[ix]
    groups=days*2+(f.board[ix] if board else 0)
    raw=db.x[ix][:,[0,2,32,44]]/np.array([.03,.10,.02,1.])
    a,b=[],[]
    for g in np.unique(groups[flag]):
        j=np.flatnonzero((groups==g)&flag)
        k=np.flatnonzero((groups==g)&~flag)
        if not len(k):continue
        for pos in j:
            z=k
            if nearest:
                diff=((raw[k]-raw[pos])**2).sum(1)
                z=k[[int(np.argmin(diff))]]
            a.append(pos)
            b.append(z)
    return np.array(a,int),b


def excess(db,ix,flag,f,net,p,day,label):
    t=db.t[ix]
    a,b=period(db,p)
    for how,market,near in (('same',False,False),('board',True,False),('closest',True,True)):
        ids,peers=matched(db,ix,flag,f,market,near)
        ref=np.array([net[z].mean() for z in peers])
        active=(t[ids]>=a)&(t[ids]+20<=b)
        if active.sum()<10:continue
        own=100*net[ids][active]
        other=100*ref[active]
        difference=own-other
        days=t[ids][active]
        target=np.zeros((b-a+1,2))
        np.add.at(target,days-a,np.column_stack([difference,np.ones(len(days))]))
        supported=target[:,1]>0
        interval={}
        for length in (20,60):
            draw=circular_sum(target,length,4000,3501+length)
            good=draw[:,1]>0
            if good.mean()>.95:
                interval['ci'+str(length)]=np.percentile(draw[good,0]/draw[good,1],[2.5,97.5])
        emit('rsDrift',period=p,rule=label,h=day,match=how,n=len(own),dates=supported.sum(),growth=own.mean(),
             reference=other.mean(),gain=difference.mean(),median=np.median(difference),
             ex5=np.sort(difference)[:-5].mean(),daily=(target[supported,0]/target[supported,1]).mean(),
             **interval)


def study(db):
    f=features(db)
    dates=np.array([ordinal(k) for k in db.dates])
    data=np.memmap(db.root/'statements',dtype='f8',mode='r').reshape(-1,2,WIDTH)
    assert len(data)==db.n
    base=low_atr(db,prepare(db))
    primary=original(db,base)
    book={'B':[primary]}
    for lag,j in (('first',0),('late',1)):
        t=db.t
        ts=data[:,j,0]
        d=5*j
        known=(ts>=dates[np.maximum(0,t-d-1)])&(ts<dates[np.maximum(0,t-d)])
        ix=np.flatnonzero(known&f.active)
        z=indicators(data[ix,j],dates[t[ix]])
        q=z['triple']
        ref=execute(db,ix,ATOPEN)
        for h in (3,10,20):
            net=play(db,ref,replace(REFERENCE,hold=h)).net
            for p in PER:excess(db,ix,q,f,net,p,h,lag)
        opened=execute(db,ix,Bid('open'))
        y=play(db,opened,TIME)
        conditions={'time':y,'cap':play(db,opened,SLOW),
                    'close':play(db,opened,replace(SLOW,path='close')),
                    'plus1':play(db,execute(db,ix,Bid('plus1')),TIME),
                    'high':play(db,execute(db,ix,Bid('high')),TIME),
                    'hard':play(db,execute(db,ix,Bid('open',slip=.002)),replace(TIME,haircut=1.,slip=.002))}
        for tag,mask in [('growth',q),('rest',~q),('earn',z['eps']),('accelerating',z['fast']),
                         ('rising',q&db.allowed[t[ix]]),('falling',q&~db.allowed[t[ix]])]:
            audit(db,conditions,PER,'drift',group=tag,when=lag,mask=mask,control='time',ci=tag=='growth')
        def sleeve(result,mask=q,**kw):
            return feed(db,result,tag='growth',mask=mask,sort=-f.value[ix],**kw)
        table={k:[sleeve(g)] for k,g in conditions.items()}
        table['rest']=[sleeve(y,~q)]
        table['accelerating']=[sleeve(y,z['fast'])]
        compare(db,table,PER,'drift',group=lag,control='time',curve=('time','rest'))
        book[lag+'After']=[primary,sleeve(y)]
        book[lag+'First']=[sleeve(y,seats=2),primary]
        book[lag+'Capped']=[sleeve(conditions['cap'],seats=2),primary]
        book[lag+'Act']=[sleeve(y,q&db.allowed[t[ix]],seats=2),primary]
    compare(db,book,PER,'Bdrift',control='B')
