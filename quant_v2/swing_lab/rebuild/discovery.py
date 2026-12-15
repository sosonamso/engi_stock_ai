"""Compare a price/volume path, a peer graph and joint forecasts before 2024."""
import numpy as np
from ..diagnostics import spearman
from ..evaluate import emit
from .horizon_fit import estimate, OBJECTIVES
from .common import top, allow, by_day, audit, development, train, truncate
from .book import Strategy
from .regimes import policy


def normalize(db,z):
    v=np.zeros_like(z,dtype='f4')
    for t in np.flatnonzero(db.year>=db.first):
        s=db.sl(t)
        v[s]=np.clip((z[s]-z[s].mean(0))/np.maximum(1.e-10,z[s].std(0)),-4,4)
    return v


def generated(db,fits):
    a=normalize(db,fits['union'])
    speed=a[:,:3].mean(1)
    smooth=a[:,3:6].mean(1)
    equal=(speed+smooth)/2
    g=normalize(db,fits['graph'])
    core=normalize(db,db.base)
    dec=normalize(db,db.windows['H3'])
    return dict(speed=speed,smooth=smooth,equal=equal,defense=(a[:,3]+a[:,6])*.5,
                peer=g[:,:3].mean(1),layer=.5*(core+equal),adjust=.5*(dec+equal),
                residual=.75*core+.25*normalize(db,g[:,:3].mean(1)))


def check(db,label,z,order):
    vals=[]
    for t in np.flatnonzero(db.allowed&(db.year>=db.first)):
        sl=db.sl(t)
        mask=np.isfinite(db.net[sl])
        if mask.sum()<100:continue
        i=order[t]
        if not np.isfinite(db.net[i]).all():continue
        x=db.net[sl][mask]
        y=db.net[i]
        vals.append([spearman(x,z[sl][mask]),y.mean()-x.mean(),y.mean(),(y>0).mean(),(y<-.08).mean()])
    assert len(vals)>100
    emit('rRank',mode=label,n=len(vals),means=np.mean(vals,axis=0))


def study(db):
    truncate(db)
    scores=train(db)
    audit(db)
    fits=estimate(db,trace=True)
    blend=generated(db,fits)
    for p,m in fits.items():
        specs={}
        for k,name in enumerate(OBJECTIVES):
            z=m[:,k]
            entries=db.top(z)
            check(db,p+'_'+name,z,entries)
            specs[name]=Strategy(entries)
            if name in ('quick','week','quality'):
                specs[name+'_short']=Strategy(entries,policy=policy(clock=5))
        development(db,p,specs)
    for name,z in {**scores,**blend}.items():
        entries=top(db,z)
        check(db,name,z,entries)
        orders=allow(entries,db.allowed)
        rank=by_day(db,z)
        specs={'static':Strategy(orders),'refresh':Strategy(orders,policy=policy(rank,age=3,floor=.7)),
               'all':Strategy(entries),'allRefresh':Strategy(entries,policy=policy(rank,age=3,floor=.7)),
               'spread':Strategy(orders,daily=2)}
        development(db,'basket_'+name,specs)
