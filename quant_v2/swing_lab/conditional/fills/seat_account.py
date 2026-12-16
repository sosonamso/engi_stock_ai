"""Account-to-opportunity bridge. Replay every B submission, including misses."""
from types import SimpleNamespace
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ..ledger import simulate
from .fast import ticket
from .market_index import positions


def cells(db,s,arm,span):
    a,b=span
    n=b-a
    rows=[]
    ledger=simulate(db,[s,arm],span,journal=rows)
    assert len(rows)==ledger.offered
    joined={q.ix:q for q in ledger.trades}
    assert len(joined)==len(ledger.trades)
    offers={i:(qty,amount) for component,i,qty,paid,amount,value in rows if component==s.tag}
    assert len(offers)==ledger.checks['submitted'].get(s.tag,0)
    owners=[set() for _ in range(n)]
    for q in ledger.trades:
        for t in range(q.day,q.end):
            owners[t-a].add(db.sid[q.ix])
    w,error=positions(db,ledger,[s,arm])
    stock=np.array([len(x) for x in owners])
    assert stock.max()<=10 and not np.any((stock==0)&(w[:-1].sum(1)>1.e-7))
    x=np.zeros((n,10,8))
    active=np.zeros(n,bool)
    for t in range(a,b):
        z=t-a
        if not s.queue[t]:continue
        active[z]=True
        assert len(s.queue[t])==10 and not arm.queue[t]
        for r,j in enumerate(s.queue[t]):
            item=ticket(db,s,j,b)
            i=s.ids[j]
            blocked=item.k in owners[z]
            send=i in offers
            ok=item.cost>0
            size=offers[i][0] if send else 0
            ev=100*(item.marks[-1]/item.cost-1) if ok else 0.
            cost=size*item.cost
            pnl=cost*ev/100
            assert (i in joined)==(ok and send) and not (send and blocked)
            if i in joined:
                trade=joined[i]
                assert abs(trade.cost-cost)<.01 and abs(trade.proceeds-trade.cost-pnl)<.01
            x[z,r]=ev,ok,send,blocked,cost,pnl,db.stops[i],s.cap[j]
        assert stock[z]+x[z,:,2].sum()<=10
    prior=np.lib.stride_tricks.sliding_window_view(db.allowed[a-20:b-1],20)
    assert len(prior)==n
    return SimpleNamespace(ledger=ledger,active=active,x=x,capacity=10-stock,
                 prior=prior.sum(1),previous=prior[:,-5:].sum(1),error=error)


def context(z):
    y=z.x
    ev=y[:,:,0]
    fill=y[:,:,1].astype(bool)
    send=y[:,:,2].astype(bool)
    block=y[:,:,3].astype(bool)
    w=send.sum(1)
    all_mean=ev.mean(1)
    available=np.sum(~block,axis=1)
    assert np.all(available>=w)
    mean_free=(ev*~block).sum(1)/np.maximum(1,available)
    return SimpleNamespace(y=ev,fill=fill,send=send,block=block,funded=send&fill,count=w,
       full=all_mean,free=mean_free,cost=y[:,:,4],pnl=y[:,:,5],open=z.capacity,
       limit=y[:,:,7],active=z.active,k=z.prior,lag=z.previous)


def sums(v,rows):
    full=v.full
    d=np.column_stack([v.active,full*v.active,v.count,v.count*full,v.count*v.free,
          (v.send*v.y).sum(1),v.funded.sum(1),v.cost.sum(1),v.pnl.sum(1)*100])
    return d[:rows]


def bridge(a):
    n,total,s,day,available,ordered,bought,paid,pnl=np.moveaxis(a,-1,0)
    values=np.stack([total/n,day/s,available/s,ordered/s,ordered/bought,pnl/paid],axis=-1)
    return values,np.diff(values,axis=-1)


def paired(a,b):
    """Return early pairs aligned to the same calendar. First book minus second."""
    if a.shape!=b.shape or not np.array_equal(a[:,0],b[:,0]):raise ValueError('paired dates')
    full_a=a[:,1]
    full_b=b[:,1]
    return np.column_stack([a,b,full_a*b[:,2],full_b*a[:,2]])


def differences(x):
    a,b=x[...,:9],x[...,9:18]
    u,first=bridge(a)
    v,second=bridge(b)
    cross1=x[...,18]/b[...,2]
    cross2=x[...,19]/a[...,2]
    # A's actual counts applied to both, B's actual counts applied to both.
    names=.5*((u[...,1]-cross2)+(cross1-v[...,1]))
    timing=.5*((u[...,1]-cross1)+(cross2-v[...,1]))
    original=u[...,0]-v[...,0]
    ordered=u[...,3]-v[...,3]
    net=u[...,5]-v[...,5]
    components=first-second
    bundle=np.stack([original,components[...,0],names,timing,components[...,1],components[...,2],
                 ordered,components[...,3],components[...,4],net],axis=-1)
    assert np.allclose(bundle[...,:2].sum(-1),bundle[...,2:4].sum(-1))
    assert np.allclose(bundle[...,2:6].sum(-1),ordered)
    assert np.allclose(bundle[...,7:9].sum(-1)+ordered,net)
    return bundle


def profile(v,rows,meta):
    a=(np.arange(len(v.active))<rows)&v.active
    all_mask=np.broadcast_to(a[:,None],v.y.shape)
    maxed=(v.open[:,None]==0)
    sent=v.send
    occupied=v.block
    short=(v.open[:,None]>0)&(~occupied)&(~sent)
    masks=dict(all=all_mask,duplicate=occupied,none=(~occupied)&maxed,
        passed=short,submitted=sent,funded=v.funded,missed=sent&~v.fill,notSent=~sent)
    assert np.array_equal(((masks['duplicate']*1)+masks['none']+masks['passed']+sent)[all_mask],
        np.ones(all_mask.sum()))
    rows_by_order={}
    for k,mask in masks.items():
        sel=all_mask&mask
        n=sel.sum()
        rows_by_order[k]=int(n)
        extra={}
        if n>=10:
            y=v.y[sel]
            extra=dict(ev=y.mean(),positive=100*np.mean(y>0),possible=v.fill[sel].sum(),
                dates=sel.any(axis=1).sum(),ranks=(np.where(sel)[1]+1).mean(),
                high=100*np.mean(v.limit[sel]==.05))
        emit('rsSeatOffer',part=k,n=n,**meta,**extra)
    assert rows_by_order['funded']+rows_by_order['missed']==rows_by_order['submitted']
    groups=dict(dry=v.lag==0,after=v.lag>0,up=v.k>=10,down=v.k<10,
          empty=v.open==10,noSeat=v.open==0,one=v.open==1,
          two=(v.open>=2)&(v.open<5),many=(v.open>=5)&(v.open<10))
    for label,cond in groups.items():
        select=a&cond
        n=select.sum()
        if n<10:continue
        count=v.count[select].sum()
        k=v.send[select]
        stats={}
        if count>=10:
            stats=dict(perOrder=v.y[select][k].mean(),
                       averageDay=np.average(v.full[select],weights=v.count[select]))
        emit('rsSeatGroup',part=label,dates=n,orders=count,executed=v.funded[select].sum(),
             ev=v.full[select].mean(),**stats,**meta)
    for label,lo,hi in (('first',0,3),('middle',3,7),('back',7,10)):
        ix=all_mask.copy()
        ix[:,:lo]=False
        ix[:,hi:]=False
        k=ix&v.send
        q=k&v.fill
        more={}
        if q.sum()>=10:
            more=dict(actual=v.y[q].mean(),credit=v.pnl[q].sum()/1e6,paid=v.cost[q].sum()/1e6,
                submitted=v.y[k].mean())
        emit('rsSeatRank',part=label,offers=ix.sum(),orders=k.sum(),n=q.sum(),
             ev=v.y[ix].mean(),**more,**meta)
