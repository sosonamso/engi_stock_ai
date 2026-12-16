"""How much do a five-day pivot and its cost of implementation matter?"""
from dataclasses import replace
import numpy as np
from ..lead.signals import leadership
from ..lead.tickets import paths
from ..pullback.outcomes import play,Rules
from ..rebuild.validation import circular_sum
from ..data import O,C,H,L,RAW,VOL
from ..evaluate import emit
from .measure import stats,band
from .slowpivot import FAST,SLOW,HARD,neighbors
from .cuptrades import trigger,paired
from .cup import scan,take
from .bars import calendar
from .formation import PERIODS

WINDOW=SLOW.maturity+1
NEXT=Rules(reclaim=False,days=SLOW.days,stop=SLOW.stop,gain=SLOW.gain)
DEAR=replace(NEXT,slip=.002,through=.002,extra_stop=.002,cut=1.)


def filtered(out,flag):
    """Non-submitted signals keep their place and count as zero at portfolio scale."""
    def mask(a,x=False):
        return np.where(flag,a,x)
    return replace(out,fill=mask(out.fill),reason=mask(out.reason,0),
                   end=mask(out.end,-1),target=mask(out.target,0.),
                   net=mask(out.net,np.nan),tie=mask(out.tie),gap=mask(out.gap),
                   lock=mask(out.lock),days=mask(out.days,0))


def after(db,e,li,meta):
    day=meta['entry']
    fired=day>e.t
    now=np.where(fired,day,e.t)
    assert np.all(now-e.t<=SLOW.wait)
    names=e.sid
    close=db.tape[db.lut[now,names]]
    v=db.tape[db.lut[now[:,None]-np.arange(1,21),names[:,None]],VOL].mean(1)
    hold=fired&(close[:,C]>=li.price)
    high=hold&(close[:,VOL]>=1.5*v)
    bar=db.tape[db.lut[np.minimum(now+1,db.days-1),names]]
    bounded=(bar[:,O]<=li.cap)&(bar[:,RAW]<=li.cap*close[:,RAW]/close[:,O])
    # These synthetic events are for the one opening auction only.
    # play() reads t, sid and (if reclaim=True) peak, never ix, day or base.
    events=replace(e,t=now)
    base=play(db,events,NEXT)
    hard=play(db,events,DEAR)
    orders=dict(nextOpen=filtered(base,fired),ceiling=filtered(base,fired&bounded),
                close=filtered(base,hold),burst=filtered(base,high),closeHard=filtered(hard,hold))
    for z in orders.values():assert np.all(z.end[z.fill]>now[z.fill])
    return orders


def cases(db,c):
    e=c.e
    valid=np.ones(len(e),bool)
    li=trigger(db,c)
    ref,meta=paths(db,e,li,SLOW,valid)
    suite={'pivot':ref,'immediate':play(db,e,NEXT),
           'fast':paths(db,e,li,FAST,valid)[0],'hard':paths(db,e,li,HARD,valid)[0]}
    for name,v in [('raise50',.005),('raise100',.010)]:
        high=replace(li,price=li.price*(1+v))
        suite[name]=paths(db,e,high,SLOW,valid)[0]
    suite.update(after(db,e,li,meta))
    return suite,meta


def flags(db,c):
    e=c.e
    q=db.tape[db.lut[e.t[:,None]+np.arange(-14,1),e.sid[:,None]]]
    r=q[:,:,H].reshape(-1,3,5).max(2)/q[:,:,L].reshape(-1,3,5).min(2)-1.
    tight=(r[:,0]>r[:,1])&(r[:,1]>r[:,2])&(r[:,2]<=.7*r[:,0])
    dry=c.mask['dry']
    return dict(all=np.ones(len(e),bool),tight=tight,other=~tight,dry=dry,loud=~dry,
                both=tight&dry,notBoth=~(tight&dry))


def groupcheck(db,c,tag='day'):
    e=c.e
    suite,meta=cases(db,c)
    groups=flags(db,c)
    for p,years in PERIODS.items():
        a,b=span=db.span(*years)
        ok=(e.t>=a)&(e.t+WINDOW<=b)
        for k,z in suite.items():
            for g,q in groups.items():
                if k not in ('pivot','close') and g!='all':continue
                use=ok&q&z.fill
                extras={}
                if use.any():
                    sid,ix=np.unique(e.sid[use],return_inverse=True)
                    r=100*z.net[use]
                    y=np.bincount(ix,weights=r)
                    first=np.argsort(y)[-5:]
                    rest=r[~np.isin(ix,first)]
                    if len(rest)>=10:extras['remove5']=rest.mean()
                    extras['symbols']=len(sid)
                    extras['scaled']=r.mean()*(1 if k=='fast' else 4./7)
                    if k=='pivot':
                        extras['late']=meta['late'][use].sum()
                if use.sum()<10:extras={}
                emit('mxConfirm',period=p,frame=tag,mode=k,group=g,**extras,
                     **stats(e,z,q,span,WINDOW,ci=(g=='all' or k=='pivot')))
        for result in paired(e,span,groups['all'],WINDOW,suite,'pivot'):
            emit('mxConfirmCI',frame=tag,period=p,**result)
        sizes=np.array([1. if k=='fast' else 4./7 for k in suite])
        # Keep all original signals as order opportunities; never reuse released funds.
        series=np.column_stack([np.where(z.fill,z.net*100,0.) for z in suite.values()])
        risk=series*sizes
        joint_test(e,span,p,tag,ok,risk-risk[:,[list(suite).index('fast')]],list(suite),'fast')


def joint_test(e,span,p,frame,mask,delta,names,ref):
    a,b=span
    x=np.zeros((b-a+1,1+len(names)))
    np.add.at(x,e.t[mask]-a,np.column_stack([np.ones(mask.sum()),delta[mask]]))
    mu=x[:,1:].sum(0)/mask.sum()
    for d in (20,60):
        z=circular_sum(x,d,4000,58972+a+d)
        z=z[z[:,0]>0]
        joint,single=band(z[:,1:]/z[:,:1],mu)
        for j,k in enumerate(names):
            emit('mxConfirmGap',period=p,frame=frame,mode=k,control=ref,
                 block=d,n=mask.sum(),diff=mu[j],joint=joint[:,j],marginal=single[:,j])


def matched(db,tr,raw,strict):
    ix,_=neighbors(db,tr,raw,strict)
    short,mapping=np.unique(ix.ravel(),return_inverse=True)
    z=raw.cut(short)
    pair=mapping.reshape(ix.shape)
    pts=z.e.subset(pair[:,0])
    assert z.mask['strict'][pair[:,0]].all() and not z.mask['strict'][pair[:,1:]].any()
    suite,_=cases(db,z)
    def gap(out):
        x=np.where(out.fill,out.net*100,0.)[pair]
        return x[:,0]-x[:,1:].mean(1)
    delta=np.column_stack([gap(out) for out in suite.values()])
    for p,years in PERIODS.items():
        a,b=span=db.span(*years)
        keep=(pts.t>=a)&(pts.t+WINDOW<=b)
        joint_test(pts,span,p,'day',keep,delta,list(suite),'neighbors')


def study(db):
    tr=leadership(db)
    cal=calendar(db.dates)
    for weekly in (False,True):
        raw=scan(db,tr.valid,cal,weekly)
        pool=take(raw)
        strict=pool.cut(pool.mask['strict'])
        groupcheck(db,strict,'week' if weekly else 'day')
        if not weekly:matched(db,tr,raw,strict)
