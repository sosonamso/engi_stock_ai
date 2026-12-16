"""Where did the added P&L originate? Trade clusters, tails, and opportunity cost."""
from collections import Counter
import numpy as np
from ...data import O,C,H,L,SEG
from ...evaluate import emit
from ...rebuild.validation import circular_sum

REPS=4000


def compare(base,r,alt,primary):
    """No hypothetical repricing: assume identical unit exits only for the same old trade."""
    old={j.ix:j for j in base.trades}
    new={j.ix:j for j in r.trades}
    assert len(old)==len(base.trades) and len(new)==len(r.trades) and not (set(old)&alt)
    assert base.nav[0]==r.nav[0]
    pct=100/base.nav[0]
    def cash(q,i):
        return (q[i].proceeds-q[i].cost)*pct
    left=set(old)
    right=set(new)-alt
    add=set(new)&alt
    result=dict(increase=(r.nav[-1]-base.nav[-1])*pct,n=len(add),
         earned=sum(cash(new,i) for i in add))
    total=result['earned']
    for side,k in [('R2',primary),('B',(left|right)-primary)]:
        a=left&k
        b=right&k
        both=a&b
        assert all(old[i].day==new[i].day and old[i].end==new[i].end and
           abs(old[i].pnl-new[i].pnl)<1.e-9 for i in both)
        skipped=sum(cash(old,i) for i in a-b)
        included=sum(cash(new,i) for i in b-a)
        size=sum(cash(new,i)-cash(old,i) for i in both)
        d=round(included-skipped+size,10)
        total+=d
        result[side]=dict(before=len(a),after=len(b),both=len(both),lost=len(a-b),
              gained=len(b-a),skipped=skipped if len(a-b)>=10 else None,
              included=included if len(b-a)>=10 else None,change=included-skipped,size=size,diff=d)
    assert abs(total-result['increase'])<1.e-6
    if len(add)<10:return dict(n=len(add))
    return result


def summary(y):
    n=len(y)
    row=dict(n=n)
    if n<10:return row
    win=y>0
    loss=~win
    pos=y[win].sum()
    neg=-y[loss].sum()
    gain=y[win].mean() if win.any() else None
    pain=-y[loss].mean() if loss.any() else None
    row.update(win=100*win.mean(),ev=y.mean(),median=np.median(y),gain=gain,loss=pain,
        ratio=gain/pain if pain and gain else None,pf=pos/neg if neg else None,
        breakeven=100*pain/(gain+pain) if pain and gain else None,
        deep=(y<=-8).sum(),bad4=(y<=-4).sum(),plus8=(y>=8).sum(),plus15=(y>=15).sum(),
        tail=np.sort(y)[:int(np.ceil(.05*n))].mean(),q05=np.percentile(y,5),q95=np.percentile(y,95))
    for k in [1,3,5,10]:
        if len(y)-k>=10:row['without'+str(k)]=np.sort(y)[:-k].mean()
    return row


def group(t,k,y,v):
    count=np.bincount(k)
    n=(count>0).sum()
    p=np.bincount(k,weights=v)
    positive=v[v>0].sum()
    days=np.bincount(t)
    return dict(names=n,maxNameShare=100*count.max()/len(y),dates=(days>0).sum(),
        positiveShare=100*np.sort(v)[-5:].sum()/positive if positive>0 else None,
        bestNames=100*np.sort(p)[-3:].sum()/positive if positive>0 else None,
        dayEqual=np.mean(np.bincount(t,weights=y)[days>0]/days[days>0]),
        nameEqual=np.mean(np.bincount(k,weights=y)[count>0]/count[count>0]))


def interval(t,y,span,block):
    a,b=span
    days=np.zeros((b-a+1,4))
    np.add.at(days,t-a,np.column_stack((np.ones(len(y)),y>0,np.maximum(y,0),np.maximum(-y,0))))
    v=circular_sum(days,block,REPS,block+43068+len(days))
    n,w,p,l=v.T
    ok=(n>0)&(w>0)&(n>w)&(l>0)
    if ok.mean()<.95:return dict(defined=100*ok.mean())
    n,w,p,l=[item[ok] for item in (n,w,p,l)]
    gain=p/w
    cost=l/(n-w)
    mean=(p-l)/n
    def ci(v):return np.percentile(v,[2.5,97.5])
    return dict(defined=100*ok.mean(),win=ci(100*w/n),ev=ci(mean),gain=ci(gain),loss=ci(cost),
       ratio=ci(gain/cost),profit=ci(p/l),above60=100*(w/n>.6).mean(),positive=100*(mean>0).mean(),
       joint=100*((w/n>.6)&(gain>cost)&(mean>0)).mean())


def timing(db,trades):
    """Recovery open only. Other exits, breaks, and locks have separate counts."""
    values=[]
    for tr in trades:
        if tr.reason!='recovery':continue
        k=db.sid[tr.ix]
        a=tr.day
        b=tr.end
        assert a<b
        path=db.tape[db.lut[a:b+1,k]]
        assert np.all(path[:,SEG]==path[0,SEG])
        close=path[-2,C]/path[0,O]
        end=path[-1,O]/path[0,O]
        low=min(path[:-1,L].min(),path[-1,O])/path[0,O]
        high=max(path[:-1,H].max(),path[-1,O])/path[0,O]
        lowest=path[:-1,C].min()/path[0,O]
        values.append([(close-1)*100,(end-close)*100,100*(end-1-tr.pnl),100*tr.pnl,
             100*(low-1),100*(high-1),100*(lowest-1),b-a+1])
    if len(values)<10:return dict(n=len(values))
    day,gap,drag,net,worst,high,lowest,age=np.asarray(values).T
    np.testing.assert_allclose(day+gap-drag,net)
    return dict(n=len(values),atClose=day.mean(),lastGap=gap.mean(),fees=drag.mean(),net=net.mean(),
        win=100*(net>0).mean(),hitOpen=100*(gap>0).mean(),positiveDown=((day>0)&(net<=0)).sum(),
        lossUp=((day<=0)&(net>0)).sum(),minClose=lowest.mean(),maxPath=high.mean(),minPath=worst.mean(),
        min10=(worst<=-10).sum(),min8=(worst<=-8).sum(),min4=(worst<=-4).sum(),
        winAfter8=((worst<=-8)&(net>0)).sum(),winAfter4=((worst<=-4)&(net>0)).sum(),
        first=(age==2).sum(),half=(age<=5).sum(),mean=age.mean(),belowClose8=(lowest<=-8).sum())


def detail(z,r,q,meta):
    db=z.db
    b=[v for v in r.trades if v.ix in q.alt]
    if len(b)<10:return
    ix=np.array([v.ix for v in b])
    x=np.searchsorted(z.i,ix)
    y=np.array([100*v.pnl for v in b])
    v=np.array([(w.proceeds-w.cost)*100/r.nav[0] for w in b])
    t=db.t[ix]
    k=db.sid[ix]
    span=(r.t0,r.last)
    first=z.f
    row=summary(y)
    row.update(group(t,k,y,v))
    row.update(first=int(t.min()-r.t0),last=int(r.last-t.max()),**dict(reasons=dict(Counter(a.reason for a in b))))
    emit('rsLiquidFills',**meta,**row)
    emit('rsLiquidExit',**meta,**timing(db,b))
    for block in (20,60,120):
        if block<=r.last-r.t0+1:emit('rsLiquidBand',block=block,**meta,**interval(t,y,span,block))
    if meta['period']!='main' or meta['group']!='regular':return
    pt=z.points[x]
    h=z.mon.rank[ix]
    avg=first.turn[ix]
    prev=z.mon.index[db.lut[t-1,k]]
    repeat=(prev>=0)&(z.mon.points[np.maximum(prev,0)]>=90)
    masks=dict(under94=pt<94,above94=pt>94,exact=pt==94,top10=h<=10,other=h>10,
         repeat=repeat,earlier=~repeat,lastUp=db.x[ix,0]>0,lastDown=db.x[ix,0]<=0,
         kospi=first.board[ix]==0,kosdaq=first.board[ix]==1,b30=avg<5.e9,b50=(avg>=5.e9)&(avg<1.e10),
         b100=avg>=1.e10,deep=db.breadth[t,0]<.20,mild=db.breadth[t,0]>=.20,
         positive=first.ma5[ix],negative=~first.ma5[ix],alsoRsi=first.rsi5[ix],rsiFalse=~first.rsi5[ix],
         fall=db.breadth[t,0]<=db.breadth[t-1,0],rise=db.breadth[t,0]>db.breadth[t-1,0],
         target20=z.v.rate[t]>=.10,other20=z.v.rate[t]<.10)
    for label,mask in masks.items():
        cell=summary(y[mask])
        if mask.sum()>=10:
            cell.update(group(t[mask],k[mask],y[mask],v[mask]))
            cell.update(total=v[mask].sum())
        emit('rsLiquidCell',**meta,part=label,**cell)
