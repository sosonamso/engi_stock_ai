"""Cross the prior set of B routes with bounded recovery orders, including 2019-21."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..features import features
from .execution import plan
from .fast import years
from .hold_points import dashboard,historical
from .liquid_budget import run,MENU
from .liquid_scores import flagset,offer
from .scorevintage import version,INTERVALS
from .contest import bands
from .contest_books import prepared,account,modes,WINDOWS
from .deployment import capacity

REPS=4000
CHOICES=('base','full','pair','four')
ROUTES=('standard','touch','liquidOpen','zoneWait')
SCOPE=('all','early','main','prior','2020','2026','recent')


def budget(z,src,arm,route,span,parts,volume):
    book,flag,ready=parts
    ratios=[capacity(k)/.005 for k in WINDOWS[volume]]
    changed=book
    if volume!='default':
        changed=[]
        for enabled,daily,row in book:
            orders=[]
            for q in row:
                c=int(not flag[q.j]) if enabled else 2
                orders.append(replace(q,liquidity=q.liquidity*ratios[c]))
            changed.append((enabled,daily,orders))
    return SimpleNamespace(z=z,b=src[route][0],q=arm,span=span,duration=years(z.db,span),
        agenda=changed,pause=ready)


def verify(z,src,arm,route,span,vol,r):
    v=account(z.db,src,arm.src,route,span,vol)
    err=np.max(np.abs(v.nav-r.nav))
    assert err<.02 and r.stats['n']==len(v.trades) and len(r.orders)==v.offered
    return err


def contrasts(choices):
    out=[]
    for k in choices:
        route,mode=k.split('.')
        for c in ('standard.base',route+'.base','standard.'+mode,route+'.full'):
            if c!=k and c in choices and (k,c) not in out and (c,k) not in out:out.append((k,c))
    return out


def replay(z,src,arms,p,origin,tag):
    db=z.db
    span=db.span(*INTERVALS[p])
    major=origin=='replica' and p in ('all','main','early')
    volumes=('default','auction','equal') if major or p=='all' else ('default',)
    all_values={v:{} for v in volumes}
    for route in ROUTES:
        prepared_orders=prepared(db,src,arms['full'].src,route,span)
        for vol in volumes:
            s=budget(z,src,arms['full'],route,span,prepared_orders,vol)
            for policy in CHOICES:
                key=route+'.'+policy
                r=run(s,MENU[policy])
                all_values[vol][key]=r
                meta=dict(period=p,origin=origin,capacity=vol,group=tag,mode=key)
                if policy in arms and major and tag=='regular':
                    err=verify(z,src,arms[policy],route,span,vol,r)
                    emit('rsComboProof',**meta,error=err,submissions=len(r.orders))
                fields=('total','cagr','dd','n','extra','r','b','peak','peakSeats','day','tail',
                    'exposure','shock20','trade','profit')
                emit('rsComboBook',**meta,**{k:r.stats[k] for k in fields if k in r.stats})
    if major and tag=='regular':
        for vol in volumes:
            if p!='all' and vol!='default':continue
            values=all_values[vol]
            keys=list(values)
            x=np.column_stack([np.diff(np.log(r.nav)) for r in values.values()])
            for metric,item in bands(x,keys,contrasts(keys),years(db,span),60,REPS):
                emit('rsComboCI',metric=metric,origin=origin,capacity=vol,group=tag,period=p,**item)
    return all_values


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    f=features(db)
    history=[(db.dates[t],db.dates[t+20],int(mon.regime[t]),db.base[db.sl(t)],historical(db,t))
        for t in range(db.days-20) if db.year[t]>=2016]
    for origin in ('replica','grow'):
        z=flagset(db,mon,f,first=2019,points=version(db,mon,history,origin))
        for tag in ('regular','hard'):
            src=modes(plan(db,top,tag))
            arms={key:offer(z,t,tag) for key,t in (('base','base'),('full','liquid'))}
            for p in INTERVALS:
                if p not in SCOPE and (tag!='regular' or origin!='replica'):continue
                replay(z,src,arms,p,origin,tag)
