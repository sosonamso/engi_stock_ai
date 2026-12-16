"""Planned stop losses versus their realisable next-session counterparts."""
from collections import defaultdict
from dataclasses import replace
import numpy as np
from ...data import HOLD
from ...shortlist import prepare
from ...evaluate import emit
from ...joint.accounts import effects
from ..ledger import simulate,metrics
from ..statistics import period
from .execution import plan,recovery_arms
from .hold_trials import tables,held_ids
from .stop_path import (EXITS,SIZES,GUARDS,policy,losses,Replay,decompose,
                       decomposition,comparison)
from .reentry import ERAS


def cohorts(replay,span,book,meta,allnames=False):
    db=replay.db
    if allnames:members=replay.j
    else:members=held_ids(db,book)
    pieces=defaultdict(list)
    checks=defaultdict(list)
    counts=defaultdict(int)
    for i in sorted(members):
        if not span[0]<=db.t[i]<=span[1]-HOLD:continue
        result=replay.at(i,'standard',span[1])
        if not result:continue
        counts['trades']+=1
        v,z=result
        if v.alert:
            counts['cross']+=1
            if z.reason=='stop':
                v0=decompose(db,v,z)
                pieces['all'].append(v0)
                pieces['small' if v0[1]<=1+1.e-8 else 'large'].append(v0)
                pieces['first' if v0[7]==1 else 'later'].append(v0)
                pieces['early' if v0[7]<=5 else 'late'].append(v0)
            else:
                assert z.reason=='break'
                counts['gap']+=1
        for key in EXITS[1:]:
            if key not in GUARDS and v.alert is None:continue
            w,b=replay.at(i,key,span[1])
            assert abs(b.cost-z.cost)<.00001
            role='guard' if key in GUARDS else 'stops'
            if role=='guard' and not (b.reason=='guard' or w.both):continue
            record=(db.t[i],100*z.pnl,100*b.pnl,b.end-z.end,b.reason=='target',b.reason=='guard',
                       w.gap,w.both,b.end!=z.end or b.reason!=z.reason,z.reason=='target' and b.reason!='target')
            checks[key,role].append(record)
            if key=='none' and v.alert:
                small=v.stop-v.alert[1]<=.01+1.e-10
                checks[key,'slight' if small else 'severe'].append(record)
    counts['gap']+=0
    assert counts['cross']==len(pieces['all'])+counts['gap']
    extra=dict(pool='offers' if allnames else 'funded',**meta)
    emit('rsSLCount',**extra,**counts)
    for part,a in pieces.items():emit('rsSLGap',**extra,part=part,**decomposition(a))
    for (key,part),q in checks.items():emit('rsSLSame',**extra,part=part,mode=key,**comparison(q,span))


def portfolio(replay,s,arm,span,meta,rich):
    db=replay.db
    names=EXITS+SIZES if rich else ('standard','two','shallow','none','guard','stressLow','risk','buffer','small')
    matrix={}
    core=meta['period']=='all' and rich
    for k in names:
        src=policy(db,s,k)
        result=simulate(db,[src]+([arm] if arm else []),span)
        assert result.checks['unresolved']==0
        matrix[k]=result
        old={v.ix for v in matrix['standard'].trades}
        same=len(old&{v.ix for v in result.trades})
        emit('rsSLBook',**meta,mode=k,common=same,guards=sum(t.reason=='guard' for t in result.trades),
                        **metrics(db,result,core))
        emit('rsSLLoss',**meta,mode=k,**losses(db,result))
        if k in EXITS[1:] and (rich or k in ('none','guard')):
            emit('rsSLAttr',**meta,mode=k,**replay.attribution(matrix['standard'],result,k))
    base=matrix['standard']
    original=simulate(db,[s]+([arm] if arm else []),span)
    np.testing.assert_allclose(original.nav,base.nav,rtol=0,atol=.01)
    pairs=[(k,'standard') for k in names[1:]]+[('buffer','risk'),('buffer','small'),('guard','stressLow')]
    if rich:pairs+=[('guard','targetFirst'),('shallow','two'),('buffer','smaller')]
    ret=np.column_stack([np.log1p(r.series()) for r in matrix.values()])
    for b in (20,60):
        for q in effects(ret,base.length,list(matrix),pairs,b,4000):emit('rsSLCI',**meta,block=b,**q)
    return base


def run(db,s,arm,entry,tag):
    replay=Replay(db,s)
    for p,w in ERAS.items():
        span=period(db,w)
        primary=entry=='B' and tag=='regular'
        if not primary and p not in ('all','recent','main'):continue
        meta=dict(entry=entry,period=p,group=tag)
        for g in ('solo','combo'):
            if g=='combo' and p not in ('all','recent'):continue
            rich=primary and g=='solo'
            book=portfolio(replay,s,arm if g=='combo' else None,span,dict(**meta,overlay=g),rich)
            if rich or (g=='solo' and p=='all'):
                cohorts(replay,span,book,meta)
                if p in ('all','main','recent') and primary:cohorts(replay,span,book,meta,True)


def study(db):
    top=prepare(db)
    for tag,arm in recovery_arms(db).items():
        for entry,s in tables(plan(db,top,tag)).items():
            run(db,s,replace(arm,daily=2),entry,tag)
            print('STOPS_READY',tag,entry,flush=True)
