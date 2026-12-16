"""Conditional entry on RSI panic days and price tolerance for the B sleeve."""
from dataclasses import replace
import numpy as np
from ..shortlist import prepare
from ..stages import low_atr
from ..rebuild.book import TESTS
from .breadth import market,NORMAL,HARD
from .features import features
from .bplace import stop,flatix
from .orders import Bid,execute
from .outcome import play
from .ledger import compare,feed,original
from .statistics import period,stats
from ..evaluate import emit

WINDOWS=('all','hist','test','prior','follow')


def surcharge(src,bps):
    """Synthetic drag on B entry cash only. Do not change price qualification."""
    assert src.classic is not None and src.y is not None and 0<=bps<=100
    x=src.y.start
    new=np.minimum(x.cap,x.raw*(1.+bps/1e4))
    assert (new>=x.raw).all() and (new<=x.cap).all()
    # B classic price paths are handled by Lot; y.net is never consulted.
    return replace(src,y=replace(src.y,start=replace(x,raw=new)))


def costs(db,plain,bid,touch,recovery):
    tables={'BPlus':[plain,recovery]}
    for bps in (0,5,10,15,25,50,100):
        for k,s in [('p',bid),('t',touch)]:
            tables[k+str(bps)]=[surcharge(s,bps),recovery]
    compare(db,tables,WINDOWS,'cashDrag',control='BPlus',ci=True)


def study(db):
    f=features(db)
    v=market(db,f,f.rsi5)
    eligible=f.only&f.rsi5&~db.allowed[db.t]&v.upper[db.t]
    ix=np.flatnonzero(eligible)
    rows=low_atr(db,prepare(db))
    raw=flatix(rows)
    for group,style,rule in [('base','strict',NORMAL),('stress','capped',HARD)]:
        terms=TESTS[style]
        bid=Bid('plus1',slip=terms.costs.slip,cross=terms.costs.through)
        main=stop(db,raw,bid,terms,tag='B')
        touch=stop(db,raw,replace(bid,proof='touch'),terms,tag='B')
        opening=original(db,rows,classic=terms)
        only={'none':[main]}
        settings={'open':replace(bid,kind='open'),'one':bid,'half':replace(bid,kind='plus05'),
                  'two':replace(bid,kind='plus2'),'high':replace(bid,kind='high'),
                  'vol':replace(bid,kind='halfATR'),'touch':replace(bid,proof='touch'),
                  'rest':replace(bid,gap='rest')}
        for k,a in settings.items():
            y=play(db,execute(db,ix,a),rule)
            for p in WINDOWS:
                start,end=period(db,p)
                z=stats(y,(y.t>=start)&(y.t+10<=end))
                emit('rsGuard',group=group,mode=k,period=p,**z)
            src=feed(db,y,tag='rsi',sort=-f.value[ix])
            assert not any(q for q,ok in zip(src.queue,db.allowed) if ok)
            only[k]=[main,src]
            only[k+'2']=[main,replace(src,daily=2)]
        compare(db,only,WINDOWS,'panicBids',group=group,control='open',
                pairs=[('one','none'),('one2','open2'),('one','touch')])
        if group=='base':costs(db,opening,main,touch,only['open'][1])
