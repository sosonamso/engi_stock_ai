"""Additional backwards time challenge, plus calendar controls on recovery."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..stages import low_atr
from .statistics import period,audit
from .features import features
from .outcome import play
from .orders import execute,Bid
from .breadth import market,NORMAL,HARD
from .bplace import stop,flatix
from .ledger import original,feed,compare


def prior_b(db):
    """Same estimator initialized in 2011 instead of 2014, an analog only."""
    history=db.train_b(history_only=True)
    forecasts=np.full(db.n,np.nan)
    for yr in range(2013,2016):
        terms=[(g,v) for (s,m),(g,v) in history.items() if s>=2011 and m<yr]
        gram,rhs=sum(q[0] for q in terms),sum(q[1] for q in terms)
        assert np.shape(gram)==(250,250)
        coef=np.linalg.solve(gram+.03*np.trace(gram)/250*np.eye(250),rhs)
        for t in np.flatnonzero(db.year==yr):
            j=db.sl(t)
            if j.stop-j.start>=10:forecasts[j]=db.design(t)@coef
    db.first=2013
    rows=db.top(forecasts)
    assert all(len(r)==0 or 2013<=db.year[t]<=2015 for t,r in enumerate(rows))
    n=sum(map(len,rows))
    emit('rsInit',offers=n,days=sum(len(r)>0 for r in rows),training='2011',begin='2013',end='2015')
    return rows


def analog(db,rsi):
    x=prior_b(db)
    for label,rows in [('eight',low_atr(db,x)),('ten',x)]:
        b=original(db,rows)
        ix=flatix(rows)
        p=stop(db,ix,tag='B')
        other=stop(db,ix,Bid('plus1',proof='touch'),tag='B')
        z={'B':[b],'one':[p],'BPlus':[b,rsi],'onePlus':[p,rsi],
           'touch':[other],'touchPlus':[other,rsi]}
        compare(db,z,('origin','post'),'analog',group=label,control='B',curve=('B','onePlus'))


def study(db):
    f=features(db,'20110101')
    focus=market(db,f,f.rsi5)
    definitions={'rsi':f.rsi5,'double7':f.double7,'overlap':f.rsi5&f.ibs,'bnf12':f.dev25<=-.12}
    for group,basket in definitions.items():
        ix=np.flatnonzero(f.active&basket)
        t=db.t[ix]
        v=market(db,f,basket)
        resting=~db.allowed[t]
        x=execute(db,ix,Bid('open'))
        y=play(db,x,NORMAL)
        costly=play(db,execute(db,ix,Bid('open',slip=.002)),HARD)
        entries={'all':np.ones(len(ix),bool),'rest':resting,'five':resting&focus.shock[t],
                 'ten':resting&focus.upper[t],'own':resting&v.top[t],
                 'eight':resting&(focus.rate[t]>=.08),'twelve':resting&(focus.rate[t]>=.12)}
        table={}
        for k,flags in entries.items():
            out=feed(db,y,tag='rsi',mask=flags,sort=-f.value[ix])
            table[k]=[out]
            if group=='rsi' and k=='ten':analog(db,out)
            if k in ('own','ten'):
                table[k+'Hard']=[feed(db,costly,tag='rsi',mask=flags,sort=-f.value[ix])]
            if group=='rsi' and k in ('five','ten'):
                table[k+'Daily3']=[replace(out,daily=3)]
            if k in ('all','ten','own','five'):
                audit(db,{'open':y,'hard':costly},('early','hist','test','longAll'),'past',group,
                      mask=flags,breadth=k,ci=(k=='ten'))
        compare(db,table,('early','hist','test','follow','longAll'),'past',group=group,control='ten',
                ci=(group=='rsi'),curve=('ten','own') if group=='rsi' else ())
