"""Risk diagnostics and stress tests after seeing results for liquid, high scores."""
from dataclasses import replace
from collections import Counter
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..ledger import simulate,metrics
from ..features import features
from .hold_points import dashboard
from .execution import plan
from .contest import bands
from .contest_books import Market
from .deployment import capacity
from .liquid_scores import offer,flagset,terminal,verify,BRIEF,CORE,DETAIL
from .liquid_credit import compare,detail
from .scorecash import contributions

REPS=4000
CAPS=(10,30,100,300,500)


def book(z,b,q,span,*,capital=1.e8,market=None,cost=.005,mature=False):
    a,last=span
    if mature:
        b=replace(b,queue=[row if t+20<=last else [] for t,row in enumerate(b.queue)])
    journal=[]
    d=z.db if market is None else market
    r=simulate(d,[b,terminal(q,last,mature)],span,journal=journal,capital=capital,participation=cost)
    assert r.checks['unresolved']==0
    r.journal=journal
    return r


def report(z,b,modes,p,tag):
    db=z.db
    span=z.spans[p]
    books={}
    for mode,q in modes.items():
        r=book(z,b,q,span)
        meta=dict(group=tag,period=p,mode=mode)
        parts=contributions(r,r.journal,q.alt,q.primary,db,True)
        info=metrics(db,r,mode in ('base','high','liquid') and p=='main')
        emit('rsLiquidBook',**meta,parts=parts,**info)
        books[mode]=r
        if mode in ('high','liquid') and p in ('main','before','middle','recent','2026'):
            emit('rsLiquidChange',**meta,**compare(books['base'],r,q.alt,q.primary))
            detail(z,r,q,meta)
    if p not in ('main','2026','recent'):return books
    names=list(books)
    matches=[(k,'base') for k in names if k!='base']
    matches.extend([('liquid',k) for k in names if k not in ('base','liquid')])
    x=np.column_stack([np.log1p(r.series()) for r in books.values()])
    for block in ((20,60,120) if p=='main' and tag=='regular' else (60,)):
        if block>len(x):continue
        for metric,row in bands(x,names,matches,books['base'].length,block,REPS):
            emit('rsLiquidCI',period=p,group=tag,metric=metric,block=block,**row)
    return books


def budget(z,b,modes,tag):
    for p in ('main','2026'):
        span=z.spans[p]
        for size in CAPS:
            for case,cap,alt in [('standard',.005,.005),('both',capacity(5),capacity(5)),
                                ('oneMinute',capacity(1),capacity(1)),('onlyNew',.005,capacity(5)),
                                ('tightNew',.005,capacity(1)),('tenth',.001,.001)]:
                if tag=='hard' and size!=100:continue
                if p=='2026' and size!=100:continue
                for mode in ('base','high','liquid','small','cut4'):
                    m=modes[mode]
                    d=None if cap==alt else Market(z.db,{i:alt/cap for i in m.alt})
                    r=book(z,b,m,span,market=d,cost=cap,capital=size*1.e6)
                    v=r.metrics()
                    cells=contributions(r,r.journal,m.alt,m.primary,z.db)
                    emit('rsLiquidCap',mode=mode,cost=case,period=p,group=tag,amount=size,
                       n=v['n'],cagr=v['cagr'],dd=v['dd'],total=v['total'],exposure=v['exposure'],
                       returnNew=cells['new'].get('profit'),countNew=cells['new']['n'])


def cut_orders(z,m,keep):
    queue=[[j for j in row if not m.extra[j] or keep[m.local[j]]] for row in m.src.queue]
    return replace(m.src,queue=queue)


def cluster_id(mask,t):
    days=np.unique(t[mask])
    if not len(days):return np.full(len(t),-1,int)
    first=np.r_[True,np.diff(days)>20]
    return np.where(mask,np.searchsorted(days[first],t,side='right')-1,-1)


def influence(z,b,mode,books,tag):
    db=z.db
    p='main'
    span=z.spans[p]
    base=books['base']
    r=books[mode.mode]
    omitted=Counter()
    dt=Counter()
    issues=Counter()
    origin=np.flatnonzero(mode.extra)
    t=z.t
    k=db.sid[z.i]
    days=np.asarray(db.dates)
    inside=(t>=span[0])&(t<span[1])
    mask=np.zeros(len(t),bool)
    mask[mode.local[origin]]=True
    mask&=inside
    episodes=cluster_id(mask,t)
    def leg(d):return (d-span[0])//20
    for tr in r.trades:
        if tr.ix not in mode.alt:continue
        j=np.searchsorted(z.i,tr.ix)
        assert mask[j] and episodes[j]>=0
        profit=tr.proceeds-tr.cost
        omitted[episodes[j]]+=profit
        dt[leg(t[j])]+=profit
        issues[k[j]]+=profit
    trials={'all':np.ones(len(t),bool),'none':np.zeros(len(t),bool),
          'pre26':db.year[t]<2026,'only26':db.year[t]==2026,
          'november':(days[t]<'20261101')|(days[t]>='20261201'),
          'late':(days[t]<'20261123')|(days[t]>'20261130'),
          'around':(days[t]<'20261109')|(days[t]>'20261204')}
    for prefix,u,d in [('group',episodes,omitted),('block',leg(t),dt),('name',k,issues)]:
        which=[q for q,v in d.most_common()]
        for n in (1,3,5,10):
            trials[prefix+str(n)]=~np.isin(u,which[:n])
    for year in range(2022,2027):trials['not'+str(year)]=db.year[t]!=year
    for ix in np.unique(episodes[mask]):trials['omit'+str(ix)]=episodes!=ix
    for method,keep in trials.items():
        arm=cut_orders(z,mode,keep)
        x=simulate(db,[b,arm],span)
        if method in ('none','all'):
            np.testing.assert_allclose(x.nav,(base if method=='none' else r).nav,rtol=0,atol=1.e-6)
        v=x.metrics()
        emit('rsLiquidOmit',mode=mode.mode,group=tag,trial=method,
            removed=(mask&~keep).sum(),cases=mask.sum(),events=len(np.unique(episodes[mask])),
            activated=len(omitted),issuers=len(issues),blocks=len(dt),
            fills=sum(w.ix in mode.alt for w in x.trades),n=v['n'],cagr=v['cagr'],total=v['total'],
            dd=v['dd'],diff=v['cagr']-base.metrics()['cagr'])


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    from .score_concentration import fresh
    from .score_tape import events
    fresh(events(db,mon))
    z=flagset(db,mon,features(db))
    for tag in ('regular','hard'):
        b=plan(db,top,tag).opening
        modes={key:offer(z,key,tag) for key in (DETAIL if tag=='regular' else CORE)}
        verify(z,modes['liquid'],tag)
        for p in z.spans:
            if p.isdigit() and p!='2026' and tag=='hard':continue
            menu=BRIEF if p not in ('main','recent','2026') else modes
            selection={k:modes[k] for k in menu}
            books=report(z,b,selection,p,tag)
            if p=='main':
                for k in ('liquid','high'):influence(z,b,modes[k],books,tag)
        budget(z,b,modes,tag)
        for key in ('base','liquid','high'):
            m=modes[key]
            r=book(z,b,m,z.spans['main'],mature=True)
            emit('rsLiquidMature',mode=key,group=tag,**metrics(db,r))
