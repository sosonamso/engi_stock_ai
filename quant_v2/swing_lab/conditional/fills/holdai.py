"""Manual matched comparison of continuation vs an early sale after close 3."""
from dataclasses import replace
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..statistics import period
from .execution import plan,recovery_arms
from .hold_points import dashboard
from .hold_trials import Paths,WINDOWS,held_ids,tables,account_set,selected,attribute,paired
from .hold_learning import make,signals,train,report,NETS

SMALL=('standard','third','ai_all3','ai_price','ai_market','ai_position',
       'ai_full','ai_blend','ai_margin','ai_coin')
LARGE=SMALL+tuple('ai_'+name for name in NETS)+('ai_unanimous',)


def rules(e):
    return dict(third=e.age==3 and e.price<1.-1.e-10)


def experiment(db,paths,arm,s,forecasts,entry,tag):
    comparable,available=signals(paths,s,forecasts)
    assert tag!='regular' or comparable==available==len(s.y)
    emit('rsHoldMap',entry=entry,group=tag,overlap=comparable,sample=len(s.y),eligible=available)
    for overlay in ('solo','combo'):
        focus=overlay=='solo' and tag=='regular'
        for p,w in WINDOWS.items():
            span=period(db,w)
            meta=dict(period=p,entry=entry,group=tag,overlay=overlay)
            modes=LARGE if focus else SMALL
            pairs=[('ai_blend','third'),('ai_blend','ai_price'),('ai_blend','ai_full'),
                   ('ai_blend','ai_coin'),('ai_blend','ai_all3'),('ai_market','ai_price')]
            if p in ('recent','y26') and focus:
                modes+=('ai_scored','ai_unscored')
                pairs+=[('ai_scored','ai_unscored')]
            books=account_set(paths,arm if overlay=='combo' else None,modes,span,meta,pairs=pairs,
                          curves=modes if p=='main' and tag=='regular' else ())
            basic=books['standard']
            for k in modes[1:] if focus else ('ai_blend','ai_price','third'):
                emit('rsAttribution',**meta,mode=k,**attribute(paths,basic,books[k],k))
            if not focus:continue
            for pool in ('funded','offers'):
                ids=None if pool=='offers' else held_ids(db,basic)
                fields=dict(period=p,pool=pool,entry=entry)
                report(s,forecasts,span,ids,fields)
                records=paths.maturity(span,ids)
                for name in modes[1:]:
                    a=selected(paths,records,name,span[1])
                    emit('rsDirect',**fields,mode=name,**paired(a,span,name in
                        ('third','ai_blend','ai_price','ai_market','ai_all3','ai_full')))
            if entry=='B' and p=='main':
                for year in range(2022,2027):
                    report(s,forecasts,db.span(year,year),None,
                        dict(period=str(year),pool='calendar',entry=entry))


def study(db):
    top=prepare(db)
    mon=dashboard(db,top)
    begin=period(db,'all')[0]
    arms=recovery_arms(db)
    sets={k:tables(plan(db,top,k)) for k in arms}
    for name in ('B','touch'):
        paths=Paths(db,sets['regular'][name],mon,begin,fn=rules)
        sample=make(paths,name)
        forecasts=train(db,sample,name)
        for tag,arm in arms.items():
            actual=paths if tag=='regular' else Paths(db,sets[tag][name],mon,begin,fn=rules)
            experiment(db,actual,replace(arm,daily=2),sample,forecasts,name,tag)
            del actual
        del paths,sample,forecasts
        print('HOLD_AI_READY',name,flush=True)
