"""B-only severe losses, with or without strictly lagged investor ranks."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np

from ..data import O,C,L,HOLD
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..flow import extract
from ..rebuild.book import TESTS,Strategy,replay,record
from ..rebuild.settlement import reconcile
from ..rebuild.validation import circular_sum
from .walk import annual,PRIMARY
from .events import Events,charts
from .metrics import auc
from .supply import compare,pullbacks
from .book import gap


def risks(db,top):
    ix = np.array([i for row in top for i in row],int)
    t,k = db.t[ix],db.sid[ix]
    assert all(len(row) in (0,10) for row in top)
    e = Events(ix,t,k,t*0.,t,t*0.,t)
    r = db.net[ix]
    x = np.column_stack([db.z[ix],db.x[ix][:,[0,1,2,3,20,21,24,26,32,33,36,40,41,44]],
                         db.base[ix],np.arange(len(ix))%10,db.stops[ix],db.breadth[t],
                         db.breadth[t]-db.breadth[t-5],db.breadth[t]-db.breadth[t-20]]).astype('f4')
    seq = np.vstack([charts(db,ix[i:i+2048]) for i in range(0,len(ix),2048)])
    bars = db.tape[db.lut[np.minimum(t[:,None]+np.arange(1,6),db.days-1),k[:,None]]]
    basis = np.maximum(bars[:,0,O],1.e-8)
    breach = ((bars[:,:3,C]/basis[:,None]-1)<=-db.stops[ix,None]).any(1)
    draw = ((bars[:,:,L]/basis[:,None]-1)<=-.06).any(1)
    y = np.column_stack([r<=-.08,breach,r<=0,draw]).astype('f4')
    fitted = annual(db,e,x,seq,y,SimpleNamespace(fill=np.isfinite(r)),replace(PRIMARY,days=HOLD),
                    tag='shield',years=range(2019,2027),seeds=(11231,90617),epochs=8)
    scores = dict(atr=db.x[ix,32],joint=fitted.prob['joint'][:,0],
                  early=fitted.prob['joint'][:,1],linear=fitted.prob['linear'][:,0],
                  frozen=fitted.frozen[:,0])
    return e,r,scores


def construct(db,top,e,score):
    keep,high = [[] for _ in top],set()
    for row,p in zip(e.ix.reshape(-1,10),score.reshape(-1,10)):
        d = db.t[row[0]]
        if not np.isfinite(p).all():
            continue
        selected = np.argsort(p,kind='stable')[:8]
        keep[d] = row[np.sort(selected)].tolist()
        high.update(set(row)-set(keep[d]))
    return Strategy(keep),Strategy(top,lambda i:.05 if i in high else .10),high


def separation(db,e,r,scores,alerts,period,span):
    a,b = span
    sample = (e.t>=a)&(e.t<=b)&np.isfinite(r)
    for name,p in scores.items():
        if name in ('flow','paired','frozen') and period not in ('test','2024','2025','2026'):
            continue
        ii = sample & np.isfinite(p)
        risk = np.isin(e.ix,list(alerts[name]))
        bad = ii & risk
        rest = ii & ~risk
        u = r[ii]<=-.08
        t = e.t[ii]
        # Reduction vs the equal-count highest-ATR veto. Complete days only.
        z = np.zeros((b+1-a,3))
        for d in np.unique(t):
            sl = slice(np.searchsorted(e.t,d),np.searchsorted(e.t,d,side='right'))
            if not ii[sl].all():
                continue
            j = np.argsort(scores['atr'][sl],kind='stable')[:8]
            h = r[sl][~risk[sl]]
            s = r[sl][j]
            z[d-a] = 1.,(h<=-.08).mean()-(s<=-.08).mean(),h.mean()-s.mean()
        draw = circular_sum(z,20,4000,2145+a)
        inc = 100*draw[:,1:]/np.maximum(1.,draw[:,:1])
        emit('sxRisk',mode=name,period=period,n=len(u),rate=100*u.mean(),auc=auc(u,p[ii]),
             hot=bad.sum(),tail=100*(r[bad]<=-.08).mean(),keep=100*(r[rest]<=-.08).mean(),
             evHot=100*r[bad].mean(),evSafe=100*r[rest].mean(),overlap=np.isin(
                 e.ix[bad],list(alerts['atr'])).mean()*100,dates=z[:,0].sum(),
             change=100*z[:,1:].sum(0)/z[:,0].sum(),interval=np.percentile(inc,[2.5,97.5],axis=0))


def shield(db,z,known):
    top = prepare(db)
    e,r,scores = risks(db,top)
    scores['paired'],scores['flow'] = compare(db,e,r<=-.08,np.isfinite(r),scores['joint'],
                                              z[e.ix],known[e.ix],HOLD,'shield')
    specs = {'B':Strategy(top)}
    alerts = {}
    for name,p in scores.items():
        keep,trim,alerts[name] = construct(db,top,e,p)
        specs[name+'8'],specs[name+'Half'] = keep,trim
    assert specs['atr8'].orders == low_atr(db,top)
    gate = set(e.ix[scores['joint']>=.20])
    specs['absolute'] = Strategy([[j for j in row if j not in gate] for row in top])
    specs['absoluteHalf'] = Strategy(top,lambda j:.05 if j in gate else .10)
    periods = dict(whole=(2019,2026),recent=(2022,2026),test=(2024,2026),dev=(2019,2023),
                   **{str(i):(i,i) for i in (2024,2025,2026)})
    for period,years in periods.items():
        span = db.span(*years)
        separation(db,e,r,scores,alerts,period,span)
        for case in (('std','strict','capped') if period in ('test','recent','whole') else ('strict',)):
            base = None
            books = {}
            for k,s in specs.items():
                if k.startswith(('frozen','flow','paired')) and years[0]<2024:
                    continue
                a = replay(db,s,span,TESTS[case])
                reconcile(db,a,TESTS[case])
                if base is None:
                    base = a
                books[k] = a
                comparison = gap(a,base) if k!='B' else {}
                if k.startswith('flow'):
                    p = gap(a,books[k.replace('flow','paired')])
                    comparison.update(vsPrice=p['delta'],vsPriceCI=p['interval'])
                severe = [u for u in a.trades if u.pnl<=-.08]
                emit('sxBook',period=period,case=case,mode=k,deep=len(severe),
                     severePaid=-sum(u.pnl*u.cost for u in severe)/1.e6,
                     **record(a),**comparison)


def study(db):
    z,known = extract(db,1)
    obs = np.load(db.root/'flow.npy',mmap_mode='r')
    emit('sxCovered',n=len(obs),first=db.dates[int(obs[0,0])],last=db.dates[int(obs[-1,0])],
         samples=known.sum(),total=(db.year[db.t]>=2023).sum())
    shield(db,z,known)
    pullbacks(db,z,known)
