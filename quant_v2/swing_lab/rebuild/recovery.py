"""Confirm the initial recovery effect before the calendar boundary.

Keep a single cash book. A weak market can call for a different set of names
than an established uptrend. No margin, no daily position resizing.
"""
import numpy as np

from ..account import Rule
from ..stages import low_atr
from .book import Strategy
from .common import allow, development, states, top
from .regimes import policy


def blend(on, left, right):
    return [a if signal else b for signal,a,b in zip(on,left,right,strict=True)]


def avoid_peak(db,rows):
    """Set maximum risk to 0.8% of NAV at the closing stop. Gaps may exceed it."""
    return Strategy(rows,lambda i:min(.1,.008/db.stops[i]))


def conservative(db,rows,atr=.06,amount=5.e9):
    return [[i for i in row if db.x[i,32]<=atr and db.x[i,44]>=np.log1p(amount)][:10]
            for row in rows]


def recovery(db,scores):
    st=states(db)
    a,b,delta,lo,move=(st[k] for k in ('fast','slow','delta','low','move'))
    cold=(b<.45)&(delta>0)
    top20=db.top(scores['H3'],n=20,allowed=np.ones(db.days,bool))
    primary=[row[:10] for row in top20]
    orders=allow(primary,cold)
    safe=low_atr(db,orders)
    base=allow(top(db,scores['B']),db.allowed)
    still=allow(primary,db.allowed)
    low10=conservative(db,top20)
    option={'raw':Strategy(orders),'risk':avoid_peak(db,orders),'skip2':Strategy(safe),
            'skip4':Strategy(low_atr(db,orders,6)),'risk8':avoid_peak(db,safe),
            'reserve':Strategy(allow(low10,cold)),
            'squeeze':Strategy(orders,rule=lambda i:Rule(stop_factor=min(1.,.08/db.stops[i]))),
            'high':Strategy([sorted(row,key=lambda i:-db.x[i,32])[:8] for row in orders]),
            'lowVol':Strategy(db.top(-db.x[:,32],allowed=cold)),
            'liquid':Strategy(db.top(db.x[:,44],allowed=cold)),
            'trend':Strategy(db.top(db.x[:,5],allowed=cold)),
            'draw':Strategy(db.top(-db.x[:,2],allowed=cold)),
            'fallen':Strategy(db.top(-db.x[:,1],allowed=cold)),
            'up':Strategy(db.top(db.x[:,1],allowed=cold)),
            'best':Strategy(db.top(db.x[:,24],allowed=cold)),
            'ATR':Strategy(db.top(db.x[:,32],allowed=cold)),
            'beta':Strategy(db.top(db.x[:,12],allowed=cold))}
    for cap in (2,4,6):
        option['batch'+str(cap)]=Strategy(orders,daily=cap)
    for cap in (.04,.05,.06,.08):
        option['atr'+str(cap)]=Strategy(allow(conservative(db,top20,cap,0.),cold))
    for amount in (5,10,20):
        option['liq'+str(amount)]=Strategy(allow(conservative(db,top20,1.,amount*1e9),cold))
    for yes,name in [(a<.5,'sub'),(delta>.03,'accelerate'),(move>0,'turnWeek'),
                     (lo<.3,'fresh'),(delta>.07,'push'),(a>.2,'abovePanic'),(a>=.5,'confirmed')]:
        option[name]=Strategy(allow(orders,yes))
    for n in [5,10,15]:
        option['time'+str(n)]=Strategy(orders,policy=policy(clock=n))
    for depth in [.10,.13,.20,.25]:
        option['take'+str(depth)]=Strategy(orders,rule=Rule(levels=((1+depth,1.),)))
    development(db,'recovery',option)
    # Symmetric probes around the discovery point without the test years.
    options={}
    for threshold in [.30,.35,.40,.45,.50,.55,.60]:
        for name,flag in [('pos',delta>0),('neg',delta<=0),('any',a>=0),('up3',delta>.03)]:
            options[name+str(threshold)]=Strategy(allow(primary,(b<threshold)&flag))
    development(db,'breadthCurve',options)
    for key,second in [('B',base),('H3',still)]:
        strong=low_atr(db,second)
        paths={'plain':Strategy(second)}
        for h,g in [('all',db.allowed),('trend',db.allowed&(a>=b)),
                    ('strong',(a>=.55)&(b>=.55)),('cross',db.allowed&((a-b)>.05)),
                    ('relief',db.allowed&((a-b)>.1)),('surge',a>.75),('hot',b>.65),
                    ('extreme',db.allowed&((np.abs(a-b)>.15)))]:
            usual=allow(second,g)
            rows=blend(cold,orders,usual)
            safer=blend(cold,safe,allow(strong,g))
            paths[h]=Strategy(rows)
            paths[h+'Safe']=Strategy(safer)
            paths[h+'Half']=Strategy(rows,lambda i:.1 if cold[db.t[i]] else .05)
            paths[h+'Reserve']=Strategy(blend(cold,low10,usual))
        development(db,'double_'+key,paths)
