"""Frozen factorial comparison of conditional B admissions and an RSI overlay."""
from dataclasses import replace
import numpy as np
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.book import TESTS
from .features import features
from .orders import Bid,execute
from .outcome import play
from .bplace import stop,flatix
from .breadth import market,NORMAL,HARD,PERIODS
from .supplement import pressure
from .ledger import original,feed,compare


def split(opened,bid,condition):
    # Separate queues retain the original row order. Exactly one active daily.
    x=[row if not condition[t] else [] for t,row in enumerate(opened.queue)]
    y=[row if condition[t] else [] for t,row in enumerate(bid.queue)]
    return [replace(opened,queue=x),replace(bid,tag='break',queue=y)]


def modes(db,rows,rsi,*,terms):
    ix=flatix(rows)
    p=Bid('plus1',cross=terms.costs.through,slip=terms.costs.slip)
    base=original(db,rows,classic=terms)
    rise=stop(db,ix,p,terms,tag='B')
    b={'B':[base],'one':[rise]}
    b['two']=[stop(db,ix,replace(p,kind='plus2'),terms,tag='B')]
    b['half']=[stop(db,ix,replace(p,kind='plus05'),terms,tag='B')]
    b['touch']=[stop(db,ix,replace(p,proof='touch'),terms,tag='B')]
    b['long']=split(base,rise,db.breadth[:,1]<.5)
    b['fragile']=split(base,rise,db.breadth[:,0]<.60)
    table=dict(b)
    for k,book in b.items():table[k+'Plus']=book+[rsi['ten']]
    for name in ('eight','twelve','three','small','ramp','fifth','median'):
        table['one_'+name]=b['one']+[rsi[name]]
    return table


def recovery(db,f,v,ix,style):
    h=style=='hard'
    order=execute(db,ix,Bid('open',slip=.002 if h else .001))
    y=play(db,order,HARD if h else NORMAL)
    t=db.t[ix]
    off=~db.allowed[t]
    active=v.rate[t]
    def source(rate,**kw):
        return feed(db,y,tag='rsi',mask=off&(active>=rate),sort=-f.value[ix],**kw)
    ramp=np.clip((active-.05)/.05,0.,1.)*.1
    return dict(ten=source(.10),eight=source(.08),twelve=source(.12),
                small=source(.1,cap=.05,daily=2,seats=2),three=source(.1,daily=3),
                ramp=source(.05,cap=ramp),fifth=source(.05,daily=3),
                median=feed(db,y,tag='rsi',mask=off&(active>=.1),sort=-f.turn[ix]))


def study(db):
    f=features(db)
    v=market(db,f,f.rsi5)
    ix=np.flatnonzero(f.only&f.rsi5)
    top=prepare(db)
    low=low_atr(db,top)
    for style,terms in [('regular',TESTS['strict']),('hard',TESTS['capped'])]:
        rsi=recovery(db,f,v,ix,style)
        for tag,rows in [('eight',low),('ten',top)]:
            a=modes(db,rows,rsi,terms=terms)
            key=tag+style
            if tag=='ten':
                a={k:g for k,g in a.items() if k in ('B','one','BPlus','onePlus','twoPlus','touchPlus','halfPlus')}
            compare(db,a,PERIODS,'joint',group=key,control='B',
                    pairs=[('onePlus','one'),('onePlus','BPlus'),('onePlus','touchPlus')],
                    curve=('B','one','onePlus','BPlus','touchPlus','one_three','one_ramp'))
            if tag=='eight':
                subset={k:a[k] for k in ('B','one','BPlus','onePlus','touchPlus','one_small','one_three','twoPlus')}
                compare(db,subset,('hist','all','test'),'jointSmall',group=key,control='B',capital=1.e7)
                for k in ('one','onePlus','BPlus','touchPlus','one_ramp','one_three'):
                    pressure(db,dict(study='joint',group=key),a['B'],a[k],k)
