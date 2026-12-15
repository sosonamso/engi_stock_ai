"""Decompose B by state, entry cohort and position age before designing signals."""
import numpy as np

from ..data import SEG,O,C
from ..evaluate import emit
from ..stages import low_atr
from .book import Strategy, replay
from .common import DEV, audit, allow, by_day, development, states, top, train, truncate


def policy(rank=None, *, age=3, floor=.5, clock=None, reduce=None, protect=False):
    def decide(lot,t,price,held):
        if reduce is not None and reduce[t] and (not protect or price<1.):
            return 'reduce'
        if clock is not None and held>=clock:
            return 'rotate'
        if rank is not None and held>=age and rank[t,lot.k]<floor:
            return 'rotate'
        return ''
    return decide


def cut(db,name,r,state):
    sig=np.array([db.t[x.ix] for x in r.trades])
    ret=np.array([u.pnl for u in r.trades])
    atr=np.array([db.x[x.ix,32] for x in r.trades])
    a=state['fast'][sig]
    b=state['slow'][sig]
    dip=state['low'][sig]
    delta=state['delta'][sig]
    move=state['move'][sig]
    for v,edges,key in [(a,[.2,.35,.5,.65,.8],'breadth'),(a-b,[-.15,0,.15],'spread'),
                        (b,[.3,.5,.7],'slow'),(dip,[.15,.3,.5],'trough'),
                        (delta,[-.1,0,.1],'change'),(move,[-.15,0,.15],'week'),
                        (atr,[.025,.035,.05,.07],'atr')]:
        bands=np.searchsorted(edges,v,side='right')
        for j in range(len(edges)+1):
            mask=bands==j
            if mask.sum()<8:continue
            x=ret[mask]
            emit('rCut',period=name,field=key,bin=j,edges=edges,n=len(x),
                 avg=x.mean()*100,win=(x>0).mean()*100,loss=(x<=-.08).mean()*100,
                 dates=len(np.unique(sig[mask])),net=x.sum()*100/len(ret))


def attribution(db,name,r):
    # Exact P&L increments, in percentage points of the capital at each entry.
    buckets=np.zeros((5,4))
    for tr in r.trades:
        k=db.sid[tr.ix]
        p=db.tape[db.lut[tr.day,k]]
        prev=tr.cost
        for t in range(tr.day,tr.end+1):
            bar=db.tape[db.lut[t,k]]
            if t==tr.end:
                value=tr.proceeds
            elif bar[SEG]==p[SEG]:
                value=tr.qty*p[5]*bar[C]/p[O]
            else:
                value=prev
            change=(value-prev)/tr.cost*100
            j=np.searchsorted([1,3,5,10],t-tr.day+1)
            buckets[j] += (1,change,max(0,change),min(0,change))
            prev=value
    buckets[:,1:]/=len(r.trades)
    np.testing.assert_allclose(buckets[:,1].sum(),r.metrics()['avg'],atol=1e-7)
    emit('rAge',period=name,mode='B',buckets=buckets)


def variants(db,score,wide,state):
    a,b,lo,delta,move=(state[k] for k in ('fast','slow','low','delta','move'))
    yes=db.allowed
    base=allow(wide,yes)
    safe=low_atr(db,base)
    rank=by_day(db,score)
    heavy=np.zeros(db.n,bool)
    for row,keep in zip(base,safe):
        for i in row:
            heavy[i]=i not in keep
    out={'base':Strategy(base),'atr':Strategy(safe),'trim':Strategy(base,lambda i:.05 if heavy[i] else .1)}
    for days in (2,5,10):
        out['life'+str(days)]=Strategy(base,policy=policy(clock=days))
    for age,level in [(2,.5),(2,.8),(5,.5),(5,.8),(10,.8)]:
        out['rotate'+str(age)+'_'+str(int(100*level))]=Strategy(base,policy=policy(rank,age=age,floor=level))
    for name,condition in [('contract',a<.35),('panic',a<.20),('breakoutFail',(a<.5)&(b<.5)),
                           ('euphoria',(a>.8)&(b>.65)),('fade',(move<-.15)&(a<.55))]:
        out[name]=Strategy(base,policy=policy(reduce=condition))
        out[name+'Red']=Strategy(base,policy=policy(reduce=condition,protect=True))
    for name,gate in [('all',a>=0),('crash',a<.15),('wash',lo<.15),
                      ('early',(lo<.2)&(a>=.25)&(delta>0)),('turn',a-b>=.10),
                      ('oversold',(a<.35)&(delta>0)),('lift',(move>.15)&(a<.6)),
                      ('cold',(b<.45)&(delta>0)),('hot',(a>=.75)&(b>=.65))]:
        orders=allow(wide,gate)
        out[name]=Strategy(orders)
        if name in ('early','crash','lift','oversold'):
            out['add_'+name]=Strategy(allow(wide,yes|gate))
    for name,gate in [('notHot',b<.65),('fresh',lo<.35),('growing',move>0),
                      ('red',delta<0),('green',delta>=0),('notCrowded',a<.75)]:
        out[name]=Strategy(allow(base,gate))
    # Enter in small groups to avoid committing all cash to the first date.
    for cap in (1,2,4):
        out['ladder'+str(cap)]=Strategy(base,daily=cap)
        out['steady'+str(cap)]=Strategy(safe,daily=cap)
    return out


def study(db):
    truncate(db)
    scores=train(db)
    audit(db)
    state=states(db)
    for source,z in scores.items():
        wide=top(db,z)
        options=variants(db,z,wide,state)
        if source=='B':
            for name,period in DEV.items():
                book=replay(db,options['base'],db.span(*period))
                cut(db,name,book,state)
                attribution(db,name,book)
            cut(db,'always',replay(db,options['all'],db.span(*DEV['dev'])),state)
        development(db,'phase'+source,options)
