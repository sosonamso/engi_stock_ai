"""Rolling appointment-date robustness and asymmetric capacity diagnostic."""
from dataclasses import replace
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..statistics import period
from ..ledger import simulate
from .execution import plan,rise,source,recovery_arms
from .deployment import capacity,restart_days,outcomes,summary
from . import fast


def shrink(book,only_b=False):
    scale=capacity(5)/.005
    return [(b,limit,[replace(o,liquidity=o.liquidity*scale) for o in q]
                    if b or not only_b else q) for b,limit,q in book]


def sample(first,last,width,monthly):
    month=[d for d in monthly if d+width<=last]
    all_days=np.arange(first,last+1-width)
    return dict(month=np.array(month),daily=all_days,
                forward=all_days[::width],backward=all_days[::-width][::-1])


def both(x,y):
    # Consecutive windows share their boundary close only.
    stats=summary(y,x)
    stats['base']=np.percentile(x[:,0],[0,10,50,90,100])
    return stats


def check(db,sources,arm,books,first,last,months):
    for width in (252,756):
        selected=sample(first,last,width,months)['month']
        reset=[]
        forced=[]
        diffs=[]
        for t in selected:
            per=[]
            terminal=[]
            for s,q in zip(sources,books):
                a=fast.play(q,t,stop=t+width)['nav']
                r=simulate(db,[s,arm],(t,t+width))
                # A forced exit may only alter the final valuation.
                np.testing.assert_allclose(a[:-1],r.nav[:-1],rtol=1.e-10,atol=.01)
                diffs.append(abs(r.nav[:-1]-a[:-1]).max())
                per.append(outcomes(a,width))
                terminal.append(outcomes(r.nav,width))
            reset.append(per)
            forced.append(terminal)
        emit('rsInceptionAudit',width=width,verified=len(diffs),error=max(diffs),
             marked=both(*np.transpose(reset,(1,0,2))),liquidated=both(*np.transpose(forced,(1,0,2))))


def report(db,a,arm,tag):
    first,last=period(db,'all')
    months=restart_days(db,first,last)
    sources=[a.opening,source(a,rise(a))]
    book=[fast.prepare(db,s,arm,last,first) for s in sources]
    if tag=='regular':check(db,sources,arm,book,first,last,months)
    sizes={'normal':book,'narrow':[shrink(z) for z in book],'capB':[shrink(z,True) for z in book]}
    if tag!='regular':del sizes['capB']
    widths=(252,756)
    longest=max(widths)
    spans={w:sample(first,last,w,months) for w in widths}
    # Reuse all paths. A mark at an earlier exit never sees a later close.
    long={}
    stats={}
    for label,pair in sizes.items():
        for i,q in enumerate(pair):
            r=fast.play(q,first)
            a=np.asarray(r['nav'])
            long[label,i]=a
            for w in widths:
                stats[label,i,w]={}
            for t in spans[252]['daily']:
                m=fast.play(q,int(t),stop=min(last,int(t)+longest))
                for w in widths:
                    if t+w<=last:stats[label,i,w][t]=outcomes(m['nav'],w)
            if label in ('normal','narrow'):
                r0=simulate(db,[sources[i],arm],(first,last),participation=capacity(5 if label=='narrow' else 0))
                np.testing.assert_allclose(r0.nav,a,rtol=1.e-10,atol=.01)
    refs=dict(equal=('normal','normal'),thin=('narrow','narrow'))
    if 'capB' in sizes:
        refs.update(openBetter=('normal','capB'),waitBetter=('capB','normal'),Bonly=('capB','capB'))
    for lab,(l,r) in refs.items():
        u,v=long[l,0],long[r,1]
        emit('rsMultiCap',group=tag,mode=lab,
            original=100*((u[-1]/u[0])**(1/fast.years(db,(first,last)))-1),
            candidate=100*((v[-1]/v[0])**(1/fast.years(db,(first,last)))-1),
            baseDD=100*(u/np.maximum.accumulate(u)-1).min(),
            candidateDD=100*(v/np.maximum.accumulate(v)-1).min())
        for w in widths:
            for freq,seq in spans[w].items():
                for fresh in (True,False):
                    x,y=[],[]
                    for t in seq:
                        if fresh:
                            x.append(stats[l,0,w][t])
                            y.append(stats[r,1,w][t])
                        else:
                            x.append(outcomes(u[t-first:],w))
                            y.append(outcomes(v[t-first:],w))
                    rec=both(np.array(x),np.array(y))
                    if freq in ('forward','backward'):
                        rec.update(starts=[db.dates[i] for i in seq],ends=[db.dates[i+w] for i in seq],
                                   levels=np.array([x,y]))
                    emit('rsInception',group=tag,mode=lab,start='cash' if fresh else 'carried',
                         width=w,step=freq,**rec)


def study(db):
    top=prepare(db)
    for tag,arm in recovery_arms(db).items():
        report(db,plan(db,top,tag),replace(arm,daily=2),tag)
