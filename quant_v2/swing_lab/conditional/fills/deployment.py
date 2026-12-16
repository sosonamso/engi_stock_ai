"""Capital, liquidity caps, issuance pacing and delayed account starts.
Fresh starts use a marked-to-market NAV, not artificial liquidation. No
new periodic task, strategy update or broker connection is involved.
"""
from dataclasses import replace
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..statistics import period
from ..ledger import simulate,compare
from .execution import plan,recovery_arms,bundle
from .protect import entry_plans
from . import fast


def capacity(length):
    if length==0:return .005
    if length not in (1,5,15):raise ValueError('minutes')
    return .05*length/380.


def candidates(a):
    b=entry_plans(a)
    return {'B':b['B']['standard'],'live':b['touch']['standard'],'tp10':b['touch']['tp10'],
            'third':b['touch']['third'],'Btp10':b['B']['tp10']}


def liquidity(db,sources,arm,tag):
    # Equal cap on all new orders (including the R overlay), applied
    # before quantity rounding and any knowledge of the next open.
    for path in (0,1,5,15):
        for amount in (10,30,100,300):
            for p in ('all','test','prior',('20260101','20261214')):
                span=period(db,p)
                for key,s in sources.items():
                    if key=='Btp10' or (path in (1,15) and key in ('third','tp10')):continue
                    q=simulate(db,[s,arm],span,participation=capacity(path),capital=1.e6*amount)
                    m=q.metrics()
                    info={k:m[k] for k in ('n','offered','total','cagr','dd','win','avg','exposure','pf','worst','end')}
                    emit('rsCapital',mode=key,group=tag,period=p,size=amount,minutes=path,cap=capacity(path),
                         r=q.checks['counts'].get('rsi',0),**info)


def rotate(q):
    """Use all ten names with a constant, deterministic shift each active
    day. Avoid picking which eligible days to skip from realized results."""
    z=[]
    j=0
    for items in q:
        if len(items):
            at=j%len(items)
            items=list(items[at:])+list(items[:at])
            j+=1
        z.append(items)
    return z


def pacing(db,sources,arm,tag):
    p=('all','old','prior','test',('20260101','20261214'))
    pairs=[]
    books={}
    for k in ('B','live'):
        s=sources[k]
        books[k]=[s,arm]
        books[k+'Rlimit']=[s,replace(arm,seats=2)]
        books[k+'Rsmall']=[s,replace(arm,seats=2,cap=.05)]
        for count in (1,2,3,5):
            books[k+str(count)]=[replace(s,daily=count),arm]
        for count in (2,5):
            books[k+'Rot'+str(count)]=[replace(s,queue=rotate(s.queue),daily=count),arm]
    for k in books:
        if k.startswith('live') and k!='live':
            pairs.extend([(k,'live'),(k,'B'+k[4:])])
    compare(db,books,p,'pacing',control='B',group=tag,pairs=pairs,curve=('B2','live2'))
    # Per-stock caps are deliberately unchanged at fewer seats. More
    # seats cannot grow exposure above cash. Remove the per-source limit
    # only when the combined limit is higher than ten.
    for slots in (6,8,12):
        simple={k:[replace(s,seats=slots),replace(arm,seats=slots)]
                for k,s in sources.items() if k in ('B','live','tp10','third')}
        compare(db,simple,p,'slots'+str(slots),control='B',group=tag,ci=False,slots=slots)


def restart_days(db,begin,end):
    return [i for i in range(begin,end+1) if i==begin or db.dates[i][:6]!=db.dates[i-1][:6]]


def outcomes(nav,width):
    # nav[0] initial cash, nav[1] first signal close, nav[2] T+1 close.
    u=np.asarray(nav[1:width+2])
    if len(u)!=width+1 or np.any(u<=0):raise ValueError('window')
    return 100*(u[-1]/u[0]-1),100*(u/np.maximum.accumulate(u)-1).min()


def summary(values,paired):
    a,d=values.T
    b,w=paired.T
    diff=a-b
    return dict(n=len(a),win=(a>0).sum(),loss20=(a<=-20.).sum(),
                dd20=(d<=-20.).sum(),higher=(a>b).sum(),safer=(d>w).sum(),
                both=((a>b)&(d>w)).sum(),returnBand=np.percentile(a,[0,10,50,90,100]),
                drawBand=np.percentile(d,[0,10,50,90,100]),delta=np.percentile(diff,[0,10,50,90,100]))


def rolling(db,sources,arm,tag):
    begin,end=period(db,'all')
    dated=restart_days(db,begin,end)
    widths=(126,252,756)
    for p in (0,5):
        stats={}
        for k,s in sources.items():
            if k=='Btp10' and p:continue
            a=fast.prepare(db,s,arm,end,begin)
            scale=capacity(p)/.005
            book=[(b,limit,[replace(ticket,liquidity=ticket.liquidity*scale) for ticket in row])
                  for b,limit,row in a]
            for size in (10,100):
                capital=size*1.e6
                check=int(np.searchsorted(db.dates,'20240101'))
                for first in (begin,check):
                    full=simulate(db,[s,arm],(first,end),capital=capital,participation=capacity(p))
                    f=fast.play(book,first,capital=capital)
                    np.testing.assert_allclose(full.nav,f['nav'],rtol=1.e-10,atol=.01)
                    assert len(full.trades)==f['n']
                for first in dated:
                    if first+min(widths)>end:continue
                    a=fast.play(book,first,capital=capital)
                    for width in widths:
                        if first+width>end:continue
                        v=outcomes(a['nav'],width)
                        stats.setdefault((size,width,k),[]).append((first,v))
        for (size,width,k),seq in stats.items():
            for start in ('2016','2020','2024'):
                for ref in ('B','live'):
                    if ref==k or (start=='2024' and width==756):continue
                    b=stats[(size,width,ref)]
                    assert [i for i,_ in b]==[i for i,_ in seq]
                    ix=[j for j,(i,_) in enumerate(seq) if db.dates[i][:4]>=start]
                    if len(ix)<10:continue
                    tr=np.asarray([seq[j][1] for j in ix])
                    ctrl=np.asarray([b[j][1] for j in ix])
                    emit('rsRestart',mode=k,group=tag,size=size,minutes=p,width=width,first=start,
                         control=ref,last=db.dates[seq[ix[-1]][0]],**summary(tr,ctrl))


def study(db):
    top=prepare(db)
    for tag,base in recovery_arms(db).items():
        arm=replace(base,daily=2)
        a=plan(db,top,tag)
        sources=candidates(a)
        pacing(db,sources,arm,tag)
        for p in ('all','test','prior'):
            old=simulate(db,[a.opening,arm],period(db,p))
            new=simulate(db,[sources['B'],arm],period(db,p))
            np.testing.assert_allclose(old.nav,new.nav,rtol=1.e-10,atol=.01)
        liquidity(db,sources,arm,tag)
        rolling(db,sources,arm,tag)
