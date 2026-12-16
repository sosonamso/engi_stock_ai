"""Paired decompositions of a one-session pause. No broker or new selectors."""
from dataclasses import replace
from datetime import date
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..ledger import simulate
from ..statistics import period
from .deployment import capacity
from .execution import plan,recovery_arms
from .hold_trials import tables
from .marketedge import ERAS
from .seatclock import RANGES
from .exit_path import (NAMES,EFFECTS,changes,parts,rule,four,logs,levels,
                         result,band)

REPS=4000

def record(db,r):
    m=r.metrics()
    v={k:m[k] for k in 'n cagr dd total win avg end break exposure'.split()}
    b,s=parts(db,r)
    v.update(nB=len(b),nR=len(s),skipped=r.banned,submitted=r.offered)
    assert r.checks['unresolved']==0
    return v


def check(db,src,arm,span,meta):
    records=four(db,src,arm,span,meta['minute'],meta['size'],meta['window']=='full')
    x=logs(records)
    years=records[0].length
    y=levels(x,years)
    for j,(name,r) in enumerate(zip(NAMES,records)):
        row=record(db,r)
        assert abs(row['cagr']-y[0,j])<.00001 and abs(row['dd']-y[1,j])<.00001
        emit('rsAfterCash',**meta,mode=name,**row)
    for tab,j in (('solo',0),('shared',2)):
        detail,summary=changes(db,*records[j:j+2])
        emit('rsAfterMatch',**meta,mode=tab,**summary)
        for bucket,value in detail.items():
            emit('rsAfterProfit',**meta,mode=tab,bucket=bucket,**value)
    for k,label in enumerate(('cagr','draw')):
        for lab,v in zip(EFFECTS,result(y)[k]):
            emit('rsAfterDiff',**meta,mode=lab,metric=label,diff=v)
    if meta['size']!=100 or meta['window']!='any':return
    if meta['group']!='regular' and meta['period'] not in ('all','main'):return
    long=meta['period']=='all' and meta['group']=='regular' and not meta['minute']
    for b in ((20,60,120) if long else (60,)):
        for v in band(x,years,b,REPS):emit('rsAfterCI',**meta,**v)
    if meta['period']=='all' and meta['group']=='regular':
        deleted(db,span,x,meta)


def deleted(db,span,x,meta):
    a,b=span
    stamps=db.dates[a:b+1]
    days=np.diff([date.fromisoformat(t).toordinal()for t in stamps])
    assert len(days)==len(x) and min(days)>0
    year=np.asarray([int(t[:4])for t in stamps[1:]])
    for k in sorted(set(year)):
        ok=year!=k
        z=levels(x[ok],days[ok].sum()/365.25)
        emit('rsAfterOmit',**meta,year=k,retained=ok.sum(),growth=z[0],effect=result(z)[0])


def isolated(db,src,arm,span,meta):
    # R2 has a fixed initial sleeve, no access to B balances.
    m=meta['minute']
    smaller=replace(arm,seats=2,cap=.50,daily=2)
    def extra():
        return simulate(db,[smaller],span,slots=2,capital=20.e6,participation=capacity(m))
    r=extra()
    assert r.checks['unresolved']==0 and r.checks['maxSlots']<=2
    books=[rule(db,src,None,span,p,m,amount=80)for p in (False,True)]
    t=extra()
    assert [(q.ix,q.qty,q.cost,q.proceeds)for q in r.trades]==[(q.ix,q.qty,q.cost,q.proceeds)for q in t.trades]
    np.testing.assert_allclose(r.nav,t.nav,rtol=0.,atol=.001)
    diff=[]
    for j,q in enumerate(books):
        nav=q.nav+r.nav
        assert nav[0]==1.e8
        growth=100*((nav[-1]/nav[0])**(1./r.length)-1.)
        dd=100*(nav/np.maximum.accumulate(nav)-1.).min()
        bp=(q.nav[-1]-q.nav[0])/1.e6
        rp=(r.nav[-1]-r.nav[0])/1.e6
        total=100*(nav[-1]/nav[0]-1)
        assert abs(total-bp-rp)<1.e-7
        diff.append(total)
        info={'profitB':bp,'profitR':rp} if len(r.trades)>=10 else {}
        emit('rsAfterSplit',**meta,mode=NAMES[j],nB=len(q.trades),nR=len(r.trades),cagr=growth,dd=dd,
            total=total,**info)
    assert abs(diff[1]-diff[0]-(books[1].nav[-1]-books[0].nav[-1])/1.e6)<1.e-7


def study(db):
    top=prepare(db)
    for g,r in recovery_arms(db).items():
        src=tables(plan(db,top,g))['B']
        arm=replace(r,daily=2)
        for p in RANGES:
            span=period(db,ERAS[p])
            for minute in (0,5):
                meta=dict(group=g,period=p,minute=minute,size=100,window='any')
                check(db,src,arm,span,meta)
                isolated(db,src,arm,span,meta)
                if p=='all':
                    for a in (10,30,300):
                        check(db,src,arm,span,dict(meta,size=a))
                if not minute:
                    check(db,src,arm,span,dict(meta,window='full'))
