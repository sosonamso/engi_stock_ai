"""Dated exchange-relative strength, industry peers and actual theme memberships."""
from types import SimpleNamespace
import numpy as np
from ..evaluate import emit
from ..lead.signals import percentiles
from ..lead.industry import flow
from ..shortlist import prepare
from ..stages import low_atr
from .benchmarks import index_moves
from .features import features
from .orders import execute,Bid
from .outcome import play,FAST,SLOW
from .statistics import audit,period
from .community import ATOPEN,REFERENCE
from .ledger import feed,original,compare


def group_strength(members,ids,returns,amount):
    """Leave the candidate itself out of group mean and breadth.
    Multiple memberships are possible, but only one order per issue and day.
    """
    m=len(returns)
    valid,strong,leaders=[np.zeros(m,bool) for _ in range(3)]
    if not len(ids):return valid,strong,leaders
    n=np.bincount(ids)[ids]-1
    available=n>=4
    other=(np.bincount(ids,weights=returns[members])[ids]-returns[members])/np.maximum(n,1.)
    breadth=(np.bincount(ids,weights=1.*(returns[members]>0))[ids]-
             (returns[members]>0))/np.maximum(n,1.)
    hot=available&(other>=.02-1.e-10)&(breadth>=.60-1.e-10)
    # First rank by same-day traded value, then return, then stable index.
    eligible=hot&(returns[members]>=.04-1.e-10)
    order=np.lexsort((members,-returns[members],-amount[members],ids))
    z=order[eligible[order]]
    first=z[np.r_[True,np.diff(ids[z])!=0]] if len(z) else z
    valid[members[available]]=True
    strong[members[hot]]=True
    leaders[members[first]]=True
    return valid,strong,leaders


def mapped(db,f):
    sector=np.memmap(db.root/'peers',dtype='f8',mode='r').reshape(-1,3)[:,0].astype(int)
    themes=np.fromfile(db.root/'membership',dtype='<i4').reshape(-1,2)
    themes=np.unique(themes,axis=0)
    assert len(themes) and 0<=themes[0,0] and themes[-1,0]<db.n
    w=np.zeros((8,db.n),bool)
    for t in range(db.days):
        sl=db.sl(t)
        active=f.active[sl]
        if active.sum()<4:continue
        ret,amt=f.ret[sl],f.value[sl]
        w[0,sl][active]=percentiles(amt[active])>=.90
        w[1,sl][active]=percentiles(ret[active])>=.90
        group=sector[sl]
        j=np.flatnonzero(active&(group>=0))
        if len(j):w[2:5,sl]=group_strength(j,group[j],ret,amt)
        a,b=np.searchsorted(themes[:,0],[sl.start,sl.stop])
        if a==b:continue
        symbol=themes[a:b,0]-sl.start
        keep=active[symbol]
        w[5:,sl]=group_strength(symbol[keep],themes[a:b,1][keep],ret,amt)
    return SimpleNamespace(volume=w[0],rising=w[1],known=w[2],peer=w[3],top=w[4],
                           themed=w[5],hot=w[6],theme=w[7])


def relative(db,f):
    price=index_moves(db)
    idx=price[db.t,f.board,0]
    q1=f.atrMove-idx
    q5=f.atrFive-price[db.t,f.board,1]
    down=price[db.t,f.board,2]<0
    funds=flow(db)
    marks=mapped(db,f)
    for p in ('hist','test','follow','all'):
        a,b=period(db,p)
        z=f.active&(db.t>=a)&(db.t<=b)
        emit('rsLink',period=p,offers=z.sum(),indices=(z&np.isfinite(q5)).sum(),
             sector=(z&marks.known).sum(),industryHot=(z&marks.peer).sum(),
             themes=(z&marks.themed).sum(),themeHot=(z&marks.hot).sum(),themesTop=(z&marks.theme).sum(),
             flow=(z&np.isfinite(funds)).sum(),bought=(z&(funds==1.)).sum())
    return marks,q1,q5,down,funds


def candidates(f,u,q1,q5,down,funds):
    hi=q1>=1.
    five=q5>=2.
    dual=u.volume&u.rising
    pos=f.ret>0
    base=hi&pos&f.upper
    return dict(atr=f.atrMove>=1.,rrs=hi,rrs5=five,rs=base,rs5=base&five,weak=base&down,
                quiet5=five&f.quiet&u.rising,confirmed=hi&f.stockbee,
                money=dual,relative=dual&hi,industry=dual&u.peer,industryTop=u.top,
                industryKnown=dual&u.known,themeKnown=dual&u.themed,themeHot=dual&u.hot,
                themeTop=u.theme,themeRS=hi&u.theme,
                flowKnown=base&np.isfinite(funds),flow=base&(funds==1.),
                pull=five&f.vdry&(f.ret<0)&f.pos200,
                pullFlow=five&f.vdry&(f.ret<0)&f.pos200&(funds==1.))


def b_queue(db,q1,q5):
    top=prepare(db)
    low=low_atr(db,top)
    def reorder(values,trim=False):
        ordered=[]
        for t,row in enumerate(top):
            entries=row if trim else low[t]
            if not np.isfinite(values[list(entries)]).all():ordered.append(low[t]);continue
            ranked=sorted(entries,key=lambda j:-values[j])
            if trim:
                keep=set(ranked[:8])
                ranked=[i for i in entries if i in keep]
            ordered.append(ranked)
        return ordered
    table={'B':[original(db,low)]}
    for k,v in (('daily',q1),('weekly',q5)):
        table[k]=[original(db,reorder(v))]
        table[k+'Trim']=[original(db,reorder(v,True))]
    compare(db,table,('hist','test','all','follow'),'Brelative',group='eight',control='B')


def study(db):
    f=features(db)
    u,q1,q5,down,funds=relative(db,f)
    for name,flag in candidates(f,u,q1,q5,down,funds).items():
        ix=np.flatnonzero(f.only&flag)
        if len(ix)<10:continue
        periods=('follow','theme') if name.startswith('theme') else ('hist','test','follow','all')
        opened=execute(db,ix,Bid('open'))
        high=execute(db,ix,Bid('high'))
        up=execute(db,ix,Bid('plus1'))
        fast={k:play(db,x,FAST) for k,x in [('open',opened),('high',high),('plus1',up)]}
        audit(db,fast,periods,'leaders',group=name,rule='fast')
        slow={k:play(db,x,SLOW) for k,x in [('open',opened),('high',high)]}
        audit(db,slow,periods,'leaders',group=name,rule='slow',ci=False,brief=True)
        audit(db,{'open':play(db,execute(db,ix,ATOPEN),REFERENCE)},periods,'leaders',group=name,
              rule='fixed3',ci=False,brief=True)
        portfolios={k:[feed(db,v,sort=-f.value[ix])] for k,v in fast.items()}
        compare(db,portfolios,periods,'leaders',group=name,ci=False)
    if np.isfinite(q5[f.only]).mean()>.95:b_queue(db,q1,q5)
