"""A breadth regime as an observation, ranking comparison and paper route."""
from dataclasses import replace,fields
from types import SimpleNamespace
import numpy as np
from ...data import HOLD
from ...evaluate import emit
from ...shortlist import prepare
from ...joint.accounts import effects
from ..ledger import simulate,metrics
from ..statistics import period
from .execution import plan,recovery_arms
from .hold_trials import tables
from .unscored import EPOCH
from .repeats import Pause
from .recovery_zone import (CUTS,state,onset,clusters,diagnostic,screen,select,menus,random_accounts)


def route(db,available,zone):
    """Route each date before any quote. Later cash checks see the full list."""
    op,live=available['B'],available['touch']
    assert np.array_equal(op.ids,live.ids)
    flag=zone[db.t[op.ids]]
    def create(order,db,t,bar):
        assert flag[order.j]==zone[t-1]
        parent=op if zone[t-1] else live
        return parent.on_fill(order,db,t,bar)
    x,y=op.y.start,live.y.start
    values={f.name:np.where(flag,getattr(x,f.name),getattr(y,f.name)) for f in fields(x)
            if isinstance(getattr(x,f.name),np.ndarray)}
    z=replace(x,**values)
    q=[a if zone[t] else b for t,(a,b) in enumerate(zip(op.queue,live.queue))]
    return replace(op,queue=q,y=SimpleNamespace(start=z),on_fill=create)


def capacity(db,b,mask):
    when=np.arange(db.days)
    chosen=np.flatnonzero(mask&(when>=b.t0)&(when<b.last))
    lots=[x for x in b.trades if mask[db.t[x.ix]]]
    item=dict(sessions=len(chosen),deals=len(lots),entryDays=len({x.day for x in lots}))
    if not len(chosen):return item
    active=np.zeros((db.days,2),int)
    for x in b.trades:
        active[x.day:x.end,int(not db.allowed[db.t[x.ix]])]+=1
    full=active[chosen].sum(1)
    assert np.all(full<=10)
    item.update(used=full.mean(),blocked=(full==10).sum(),rsi=active[chosen,1].mean(),
                rsiDays=(active[chosen,1]>0).sum())
    if len(lots)>=10:item.update(result=np.mean([v.pnl for v in lots])*100,
                    contribution=sum(v.proceeds-v.cost for v in lots)/1.e6)
    return item


def report(db,items,meta,span,control,zone,extra=(),curve=False):
    records={}
    for mode,sources in items.items():
        contents=[]
        for s in sources:
            if isinstance(s,tuple):
                base,delay=s
                s=Pause(db,base,delay).source()
            contents.append(s)
        r=simulate(db,contents,span)
        assert r.checks['unresolved']==0
        if len(r.trades)>=10:records[mode]=r
        emit('rsZoneBook',**meta,mode=mode,**metrics(db,r,curve))
        if meta['overlay']!='zone':emit('rsZoneSeats',**meta,mode=mode,**capacity(db,r,zone))
    names=list(records)
    if control not in names:return records
    pairs=[(k,control) for k in names if k!=control]
    pairs.extend([(i,j) for i,j in extra if i in names and j in names])
    if pairs:
        q=np.column_stack([np.log1p(r.series()) for r in records.values()])
        for b in (20,60):
            for item in effects(q,records[control].length,names,pairs,b,4000):
                emit('rsZoneCI',**meta,block=b,**item)
    return records


def exclude(db,s,zone,span):
    times=np.arange(db.days)
    days=np.flatnonzero(zone&(times>=span[0])&(times<span[1]))
    group=clusters(days)
    results=[]
    for g in sorted(set(group.values())):
        keep=np.array([group.get(t,0)!=g for t in times])
        altered=replace(s,queue=select(s.queue,keep))
        r=simulate(db,[altered],span)
        if len(r.trades)>=10:
            x=r.metrics()
            results.append([x[k] for k in ('cagr','dd','n','win','avg')])
    if results:emit('rsZoneExclusion',groups=len(results),bands=np.percentile(results,[0,50,100],axis=0))


def study(db):
    top=prepare(db)
    spans={k:period(db,v) for k,v in EPOCH.items()}
    diagnostic(db,spans)
    names,pool=menus(db,top)
    zone=state(db)&(db.year>=2016)
    for tag,aux in recovery_arms(db).items():
        arm=replace(aux,daily=2)
        plan0=plan(db,top,tag)
        b=tables(plan0)
        initial,after=b['B'],b['touch']
        mixed=route(db,b,zone)
        def make(q,scale=1.):return screen(db,q,plan0.terms,scale=scale,ref=plan0.opening)
        check=select(top,zone)
        isolated=dict(standard=[make(check)],first=[make(select(top,onset(zone)))],
            later=[make(select(top,zone&~onset(zone)))],
            touch=[replace(after,queue=select(after.queue,zone))],half=[make(check,.5)],
            **{k:[make(q)] for k,q in names.items()})
        full=dict(standard=[initial],touch=[after],zoneOpen=[mixed],expiry5=[(initial,'expiry5')],
             touchWait=[(after,'expiry5')],zoneWait=[(mixed,'expiry5')])
        for p,span in spans.items():
            if tag=='hard' and p not in ('all','main','recent'):continue
            meta=dict(period=p,entry='B',group=tag)
            big=tag=='regular' and p=='all'
            zone_books=report(db,isolated,dict(**meta,overlay='zone'),span,'standard',zone,curve=big)
            if big:
                reference=zone_books['standard']
                exclude(db,isolated['standard'][0],zone,span)
                random_accounts(db,reference,plan0.opening,pool,span)
                for a,c in CUTS:
                    flags=(db.breadth[:,0]>=a)&(db.breadth[:,1]<=c)&(db.year>=2016)
                    # Lowering 50% needs a hypothetical gated list.
                    seq=db.top(db.base,allowed=flags)
                    item=simulate(db,[make(seq)],span)
                    emit('rsZoneAccountGrid',short=a,long=c,**metrics(db,item))
            for g in ('solo','combo'):
                menu={k:v+([arm] if g=='combo' else []) for k,v in full.items()}
                records=report(db,menu,dict(**meta,overlay=g),span,'standard',zone,
                      extra=[('zoneOpen','touch'),('zoneWait','zoneOpen'),('zoneWait','touchWait'),
                             ('touchWait','touch')],curve=big)
                if big and g=='solo':
                    ref=simulate(db,[plan0.opening],span)
                    np.testing.assert_allclose(ref.nav,records['standard'].nav,rtol=0,atol=.01)
        print('ZONE_READY',tag,flush=True)
