"""Joint opening rules and liquid high-score entries. No signal publication."""
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..features import features
from ..ledger import metrics
from .hold_points import dashboard
from .execution import plan
from .liquid_scores import flagset,offer
from .score_readiness import present
from .contest_books import modes,account,prepared,limits,fresh
from .contest import bands
from .deployment import restart_days,outcomes,summary

ROUTES=('standard','touch','liquidOpen','zoneWait')
ADD=('base','liquid','high','small')
REPS=4000


def pairs(keys):
    items=[(k,'standard.base') for k in keys if k!='standard.base']
    for b in ROUTES:
        a=b+'.liquid'
        if a not in keys:continue
        for anchor in [b+'.base','standard.liquid',b+'.high',b+'.small']:
            if anchor in keys and anchor!=a and (a,anchor) not in items:items.append((a,anchor))
    return items


def evaluate(z,sources,extra,tag,p,volume):
    db=z.db
    books={}
    span=z.spans[p]
    for route in ROUTES:
        for add,m in extra.items():
            key=route+'.'+add
            r=account(db,sources,m.src,route,span,volume)
            v=metrics(db,r,p=='main' and volume=='default' and tag=='regular')
            more=[s for s in r.trades if s.ix in m.alt]
            count=sum(s.ix in m.primary for s in r.trades)
            flow=dict(extra=len(more),r2=count,b=len(r.trades)-count-len(more),blocked=r.rejected)
            if len(more)>=10:
                flow.update(net=np.mean([s.pnl*100 for s in more]),
                  profit=sum(s.proceeds-s.cost for s in more)*100/r.nav[0],
                  win=np.mean([s.pnl>0 for s in more])*100)
            emit('rsJoined',mode=key,route=route,added=add,period=p,group=tag,capacity=volume,
               seat=flow,**v)
            books[key]=r
    if p in ('main','recent','2026') and (volume=='default' or p=='main'):
        keys=list(books)
        x=np.column_stack([np.log1p(v.series()) for v in books.values()])
        for metric,row in bands(x,keys,pairs(keys),books['standard.base'].length,60,REPS):
            emit('rsJoinRange',group=tag,period=p,capacity=volume,metric=metric,**row)
    return books


def restart(z,sources,extra,bench):
    width=(126,252,504)
    span=z.spans['main']
    begin,last=span
    records={}
    for route in ROUTES:
        for add in ('base','liquid','small'):
            key=route+'.'+add
            plan_=prepared(z.db,sources,extra[add].src,route,span)
            for volume in ('default','equal','auction'):
                book=limits(plan_,volume)
                baseline=bench[volume][key]
                nav,blocked=fresh(book,begin,last)
                err=np.abs(nav-baseline.nav).max()
                assert err<.02
                emit('rsJoinProof',mode=key,capacity=volume,error=err,blocked=blocked)
                for w in width:
                    if w>last-begin:continue
                    a=restart_days(z.db,begin,last-w)
                    v=np.array([outcomes(fresh(book,i,i+w)[0],w) for i in a])
                    records[key,volume,w]=v
                    for ref in dict.fromkeys(['standard.base',route+'.base','standard.liquid']):
                        if ref==key or (ref,volume,w) not in records:continue
                        base=records[ref,volume,w]
                        emit('rsJoinRoll',mode=key,control=ref,width=w,
                             capacity=volume,**summary(v,base))


def study(db):
    top=prepare(db)
    z=flagset(db,dashboard(db,top),features(db))
    present(z)
    for tag in ('regular','hard'):
        src=modes(plan(db,top,tag))
        arms={k:offer(z,k,tag) for k in ADD}
        bench={}
        for p in ('main','before','recent','middle','2026'):
            for cap in (('default','equal','auction') if p in ('main','2026') else ('default',)):
                books=evaluate(z,src,arms,tag,p,cap)
                if p=='main':bench[cap]=books
        if tag=='regular':restart(z,src,arms,bench)
