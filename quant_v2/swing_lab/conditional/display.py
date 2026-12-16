"""Re-run the deployed reduced-size queue back to 2016, without AI."""
from dataclasses import replace
import numpy as np
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.book import TESTS
from .orders import Bid
from .breadth import market
from .features import features
from .bplace import stop,flatix
from .combination import recovery
from .both import surcharge
from .ledger import original,compare
from .supplement import pressure

PERIODS=('all','hist','test','old','prior','follow','ai')


def caps(db,top):
    low=low_atr(db,top)
    high=np.zeros(db.n,bool)
    for main,tame in zip(top,low):
        high[[v for v in main if v not in tame]]=True
    return high,np.where(high,.05,.10)


def portfolio(db,top,terms,arm):
    high,c=caps(db,top)
    raw=flatix(top)
    ref=original(db,top,classic=terms,cap=c)
    base=Bid('plus1',slip=terms.costs.slip,cross=terms.costs.through)
    def conditional(**kw):
        return stop(db,raw,replace(base,**kw),terms,tag='B',cap=c)
    x=conditional()
    touch=conditional(proof='touch')
    policies=dict(B=ref,one=x,touch=touch,rest=conditional(gap='rest'),
        highOnly=replace(x,auction=~high[raw]),lowOnly=replace(x,auction=high[raw]),
        half=conditional(kind='plus05'),two=conditional(kind='plus2'),
        prev=conditional(kind='high'),atr=conditional(kind='halfATR'))
    table={k:[v] for k,v in policies.items()}
    table.update({k+'Plus':[v,arm] for k,v in policies.items()})
    return table


def study(db):
    top=prepare(db)
    f=features(db)
    m=market(db,f,f.rsi5)
    ix=np.flatnonzero(f.only&f.rsi5)
    for tag,terms in [('regular',TESTS['strict']),('hard',TESTS['capped'])]:
        arm=recovery(db,f,m,ix,tag)['ten']
        table=portfolio(db,top,terms,arm)
        compare(db,table,PERIODS,'limits',group=tag,control='B',
            pairs=[('onePlus','BPlus'),('onePlus','one'),('onePlus','touchPlus')],
            curve=('B','one','onePlus','BPlus','touchPlus'))
        if tag!='regular':continue
        drag={'BPlus':table['BPlus']}
        for bp in [0,5,10,15,25,50,100]:
            for key,label in [('one','p'),('touch','t')]:
                drag[label+str(bp)]=[surcharge(table[key][0],bp),arm]
        compare(db,drag,('all','hist','test','follow'),'drag',control='BPlus')
        for key in ('one','BPlus','onePlus','touchPlus'):
            pressure(db,dict(study='limits',group=tag),table['B'],table[key],key)
        slim={k:v for k,v in table.items() if k in ('B','one','BPlus','onePlus','touchPlus')}
        for d in [1,2,3,5]:
            slim['daily'+str(d)]=[replace(v,daily=d) for v in table['onePlus']]
            slim['rsi'+str(d)]=[table['one'][0],replace(arm,daily=d)]
        compare(db,slim,('hist','all','test','follow'),'limited',control='onePlus')
        compare(db,slim,('hist','all','test','follow'),'small',control='onePlus',capital=1.e7)
