"""What happens when a B holding loses ten dashboard points?"""
from dataclasses import replace
from collections import Counter
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..statistics import period
from ..ledger import simulate
from .execution import plan,rise,source,recovery_arms
from .hold_points import dashboard
from .hold_trials import Paths,WINDOWS,held_ids,tables,account_set,selected,attribute,paired

CORE=('standard','drop','losing','winning','falling','soft','negative','near','third','marketLoss','adverse')
EXTRA=('filter','ignoreNear','peer','gap','sparse','outside','rank','firstLoss','market',
       'thirdScore','thirdPlus','negativeLoss','off')
DIRECT=('drop','losing','winning','soft','negative','near','third','marketLoss','adverse','rank','gap')
INDIVIDUAL=('drop','losing','winning','falling','soft','near','gap','outside','sparse',
            'negative','rank','third','marketLoss','adverse','filter','firstLoss')
CUTS={'down':lambda e:e.loss,'up':lambda e:not e.loss,
      'rise':lambda e:not e.fall,'fall':lambda e:e.fall,'weak':lambda e:e.weak,
      'strong':lambda e:not e.weak,'day1':lambda e:e.age==1,
      'later':lambda e:e.age>=2,'above90':lambda e:e.prior>=90,
      'lostTop':lambda e:e.rank>10,'top':lambda e:0<e.rank<=10,
      'positive':lambda e:not e.negative,'negative':lambda e:e.negative,
      'profitRise':lambda e:not e.loss and not e.fall,
      'profitFall':lambda e:not e.loss and e.fall,
      'lossRise':lambda e:e.loss and not e.fall,'lossFall':lambda e:e.loss and e.fall,
      **{a:(lambda e,k=a:e.cause==k) for a in ('market','both','bucket','annual')}}


def describe(paths,records,span,meta,full):
    all_days=[e for r in records for e in r.days]
    x=Counter(total=len(all_days))
    for e in all_days:
        x.update(near=e.near,missing=e.missing,outside=e.rank<0,sparse=e.missing and e.rank>=0,
            eligible=not e.missing,previous=e.diff is not None,drops=e.raw_alert,alerts=e.alert,
            rebound=e.alert and not e.fall,loss=e.alert and e.loss,weak=e.alert and e.weak)
    assert x['outside']+x['sparse']==x['missing']
    assert x['eligible']+x['missing']==x['total']
    emit('rsObserved',**meta,entries=len(records),**dict(x))
    for name in INDIVIDUAL if full else ('drop','near','negative','third','marketLoss'):
        samples=selected(paths,records,name,span[1])
        emit('rsDirect',**meta,mode=name,**paired(samples,span,full or name=='drop'))
        if name!='drop':continue
        if not full:continue
        for tag,predicate in CUTS.items():
            cut=[row for row in samples if predicate(row[1])]
            emit('rsCut',**meta,part=tag,**paired(cut,span,True))


def experiments(db,paths,ref,entry,tag,recovery):
    for overlay in ('solo','combo'):
        arm=recovery if overlay=='combo' else None
        for p,w in WINDOWS.items():
            span=period(db,w)
            meta=dict(period=p,entry=entry,group=tag,overlay=overlay)
            focus=entry=='B' and tag=='regular' and overlay=='solo'
            names=CORE+EXTRA if focus else CORE
            pairs=[('losing','drop'),('soft','adverse'),('marketLoss','third')]
            if focus:pairs.extend([('thirdScore','third'),('thirdPlus','third'),('negativeLoss','negative')])
            books=account_set(paths,arm,names,span,meta,pairs=pairs,
                    curves=CORE if p=='main' and tag=='regular' else ())
            baseline=books['standard']
            original=simulate(db,[ref]+([arm] if arm else []),span)
            gap=np.max(np.abs(original.nav-baseline.nav))
            assert gap<.01
            emit('rsControl',**meta,error=gap,trades=len(baseline.trades))
            for k in DIRECT if focus else ('drop','losing','third','marketLoss'):
                emit('rsAttribution',**meta,mode=k,**attribute(paths,baseline,books[k],k))
            if tag!='regular' or overlay!='solo':continue
            for pool in ('funded','offers'):
                ids=None if pool=='offers' else held_ids(db,baseline)
                records=paths.maturity(span,ids)
                describe(paths,records,span,dict(entry=entry,period=p,pool=pool),entry=='B')
            if entry=='B' and p=='main':
                for year in range(2022,2027):
                    era=db.span(year,year)
                    records=paths.maturity(era)
                    describe(paths,records,era,dict(entry=entry,period=str(year),pool='sameYear'),False)


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    begin=period(db,'main')[0]
    for tag,arm in recovery_arms(db).items():
        a=plan(db,top,tag)
        for entry,s in tables(a).items():
            ref=a.opening if entry=='B' else source(a,rise(a))
            paths=Paths(db,s,mon,begin)
            experiments(db,paths,ref,entry,tag,replace(arm,daily=2))
            print('HOLD_READY',tag,entry,flush=True)
