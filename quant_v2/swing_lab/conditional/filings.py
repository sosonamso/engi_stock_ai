"""Time-safe reported growth and action the day AFTER the first complete bar.

Public filing dates are not announcement timestamps or consensus vintages.
The growth proxy is a change versus last year's figures in the same filing.
"""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..lead.releases import WIDTH,ordinal
from ..lead.earnings import indicators
from ..lead.industry import flow
from ..shortlist import prepare
from ..stages import low_atr
from .orders import execute,Bid
from .features import features
from .statistics import period,audit
from .outcome import play,SLOW,FAST
from .community import REFERENCE,ATOPEN
from .ledger import feed,original,compare
from .bplace import stop,flatix


def gates(db,f,table,joint):
    d=np.array([ordinal(k) for k in db.dates])
    stamps=table[:,0,0]
    z=indicators(table[:,0],d[db.t])
    lag=indicators(table[:,1],d[db.t])
    # On Monday this includes a Friday filing. Never enter at Monday's open.
    first=(stamps>=d[np.maximum(db.t-1,0)])&(stamps<d[db.t])
    recent=(d[db.t]-stamps<=10)
    available=np.isfinite(joint)
    positive=joint==1.
    good=z['triple']
    fresh=z['back']
    ok=z['known']
    rise=(f.ret>=.04-1.e-8)&(f.rvol>=1.5)&f.upper
    return dict(report=first,reportGrowth=first&good,reportOther=first&~good,
                reportEPS=first&z['eps'],turn=first&fresh,early=first&rise,
                earlyGrowth=first&good&rise,earlyControl=first&~good&rise,
                gap=first&f.ep10,second=recent&rise,secondGrowth=recent&rise&good,
                known=ok,growth=good,lag=lag['triple'],
                breakout=ok&f.highClose,breakGrowth=good&f.highClose,
                breakFlow=good&f.highClose&positive,
                flowKnown=ok&available,flowOnly=ok&positive,
                growthKnown=good&available,growthFlow=good&positive,
                flowOther=ok&~good&positive,lagFlow=lag['triple']&positive,
                quietFlow=good&positive&f.quiet,coiled=ok&f.coiled,coilGrowth=good&f.coiled,
                strongCash=good&positive&rise),first


def priority(db,mask):
    top=prepare(db)
    base=low_atr(db,top)
    for k in ('growth','lag','growthFlow'):
        a=mask[k]
        reorder=[sorted(row,key=lambda j:not a[j]) for row in base]
        book={'B':[original(db,base)],'rank':[original(db,reorder)],
              'bid':[stop(db,flatix(base))],'rankBid':[stop(db,flatix(reorder))]}
        compare(db,book,('reports','test','flow'),'Bfilings',group=k,control='B',
                pairs=[('rankBid','bid')])


def study(db):
    f=features(db)
    table=np.memmap(db.root/'statements',dtype='f8',mode='r').reshape(-1,2,WIDTH)
    assert len(table)==db.n
    joint=flow(db)
    groups,first=gates(db,f,table,joint)
    for p in ('reports','test','flow','follow'):
        a,b=period(db,p)
        z=f.active&(db.t>=a)&(db.t<=b)
        emit('rsFilingCoverage',period=p,n=z.sum(),known=(z&groups['known']).sum(),
             releases=(z&first).sum(),growth=(z&groups['growth']).sum(),
             reportGrowth=(z&groups['reportGrowth']).sum(),joint=(z&groups['growthFlow']).sum(),
             delayed=(z&groups['lagFlow']).sum(),both=(z&groups['flowKnown']).sum())
    for name,flag in groups.items():
        ix=np.flatnonzero(f.active&flag)
        if len(ix)<10:continue
        periods=('reports','test','follow','flow')
        x={k:execute(db,ix,Bid(k)) for k in ('open','high','plus1')}
        if name in ('report','reportGrowth','reportOther','reportEPS','turn','early','earlyGrowth',
                    'earlyControl','gap','second','secondGrowth'):
            fixed=execute(db,ix,ATOPEN)
            plan={str(v):play(db,fixed,replace(REFERENCE,hold=v)) for v in (3,5,10,20)}
            audit(db,plan,periods,'release',group=name,rule='fixed',ci=False,brief=True)
        for tag,rule in [('slow',SLOW),('fast',FAST),('close',replace(SLOW,path='close'))]:
            if tag=='fast' and name not in ('early','second','reportGrowth','gap','strongCash'):continue
            y={k:play(db,q,rule) for k,q in x.items()}
            audit(db,y,periods,'release',group=name,rule=tag,ci=tag=='slow',brief=tag!='slow')
            if tag=='slow' and name in ('report','reportGrowth','reportOther','early','second','growthFlow',
                    'growthKnown','flowKnown','flowOnly','breakGrowth','lagFlow','flowOther','quietFlow'):
                cases={k:[feed(db,u,sort=-f.value[ix])] for k,u in y.items()}
                compare(db,cases,('reports','test','flow'),'release',group=name,ci=False)
        del y,x
    priority(db,groups)
