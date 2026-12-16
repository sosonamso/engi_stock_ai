"""Swap one rank or one capacity schedule at a time, preserving the seat count."""
from dataclasses import replace
from itertools import permutations
import numpy as np

from ...evaluate import emit
from ...shortlist import prepare
from ..statistics import period
from .learn_fits import accumulate,coefficients,cutoff
from .priority import compare,targets
from .learn_compare import ERAS,STAT
from .hold_trials import tables
from .execution import plan,recovery_arms
from .liquidity import route
from .contest_books import pair
from .deployment import capacity
from .rulecheck import book,SIZES
from .nu_error import Family,adjusted

CORNERS=('B','lower','higher','names','slots','slotLow','slotHigh','NU')
ALL=CORNERS+('pair',)
EFFECT=('lowEffect','highEffect','slotEffect')
ENTRIES=('B','touch','mix')
PERIODS=('all','main','y26')


def cut(size):
    if not np.isfinite(size)or size<=0:raise ValueError('capital')
    return .10*1.e6*size/capacity(5)


def swap(x,y,high):
    """The slot pattern is determined before looking up a member in a bucket."""
    have=np.asarray(high)
    a,b=np.asarray(x),np.asarray(y)
    if have.dtype!=bool or a.shape!=b.shape or a.shape!=have.shape or len(a)<10:
        raise ValueError('input')
    paths=(a,b)
    low,upper=([m[have[m]==q][:10]for m in paths]for q in (False,True))
    out={}
    for j,key in enumerate(CORNERS):
        need=have[paths[j//4][:10]]
        n=int(need.sum())
        s=np.empty(10,int)
        s[need]=upper[(j>>1)&1][:n]
        s[~need]=low[j&1][:10-n]
        if len(set(s))!=10 or not np.array_equal(have[s],need):raise ValueError('seats')
        out[key]=s
    if not (np.array_equal(out['B'],a[:10])and np.array_equal(out['NU'],b[:10])):
        raise ValueError('identity')
    return out


def paths(db,top,sizes=SIZES):
    hist=accumulate(db,targets(db,first=2014),np.zeros(db.days))
    series={size:{k:[[]for _ in top]for k in ALL}for size in sizes}
    for year in range(2016,int(db.year[-1])+1):
        weights=[]
        for k in ('B','NU'):
            v,z=cutoff(hist[k+'Raw'],year)
            if db.year[z['end']]>=year:raise ValueError('date')
            w=coefficients(np.arange(250),v)
            if k=='B':np.testing.assert_allclose(w,db.coefficients[year,'B'],rtol=0.,atol=1.e-7)
            weights.append(w)
        weights=np.column_stack(weights)
        for t in np.flatnonzero(db.allowed&(db.year==year)):
            sl=db.sl(t)
            a,b=(db.design(t)@weights).T
            v=db.x[sl,44]
            adv=np.expm1(v.astype(float))
            x,y=(np.lexsort((-v,-m))for m in (a,b))
            ranking=compare(a,b,v,sl.start)
            assert ranking['B']==list(top[t])
            for size in sizes:
                selections=swap(x,y,adv>=cut(size))
                q=series[size]
                for k,index in selections.items():
                    q[k][t]=(sl.start+index).tolist()
                q['pair'][t]=ranking['pair']
                assert all(q[k][t]==ranking[k]for k in ('B','NU'))
    return series


def contribution():
    changes=np.zeros((3,len(ALL)))
    for row in permutations(range(3)):
        state=0
        for feature in row:
            to=state+(1<<feature)
            changes[feature,to]+=1./6
            changes[feature,state]-=1./6
            state=to
        assert state==7
    return changes


class Effects:
    def __init__(self,g):
        if tuple(g.names)!=ALL:raise ValueError('matrix')
        self.base=g
        self.names=ALL+EFFECT
        self.attrs=g.attrs
        self.values=g.values

    def sample(self,*args):
        delta=self.base.sample(*args)
        effects=delta@contribution()[:,1:].T
        np.testing.assert_allclose(effects.sum(1),delta[:,6],atol=1.e-8,rtol=0.)
        return np.column_stack([delta,effects])


def summary(db,series,size):
    for p in PERIODS:
        a,b=period(db,ERAS[p])
        days=np.flatnonzero(db.allowed[a:b])+a
        rows=np.array([[series[k][t]for t in days]for k in ALL])
        adv=np.expm1(db.x[rows,44].astype(float))
        thick=adv>=cut(size)
        for j,k in enumerate(ALL):
            if j<8:assert np.array_equal(thick[j],thick[j&4])
            changed=np.sum(rows[j]!=rows[0],axis=1)
            shared=np.array([len(set(v)&set(r))for v,r in zip(rows[j],rows[0],strict=True)])
            emit('rsRouteRank',period=p,size=size,mode=k,days=len(days),cut=cut(size)/1.e8,
                upper=100*thick[j].mean(),first=100*thick[j,:,0].mean(),
                different=(shared<10).sum(),matches=10*shared.mean(),changed=changed.sum(),
                slots=(thick[j]!=thick[0]).sum(),atr=100*np.mean(db.x[rows[j],32]))


def routes(db,series,size,tag):
    all_routes={}
    for k,seq in series.items():
        a=plan(db,seq,tag)
        flag=route(a,size)
        u=tables(a)
        u['mix']=pair(u['B'],u['touch'],flag)
        assert np.array_equal(a.ix,u['mix'].ids)
        all_routes[k]=u,flag
    return all_routes


def accounts(db,routes,addon,meta):
    span=period(db,ERAS[meta['period']])
    w=meta['entry']
    a,b=span
    logs=[]
    for k,(v,flag)in routes.items():
        src=v[w]
        r=book(db,src,span,meta['minute'],addon,size=meta['size'])
        m=r.metrics()
        if r.checks['maxSlots']>10:raise ValueError('slots')
        q={'n':m['n'],'offered':m['offered']}
        if m['n']>=10:
            q.update({t:m[t]for t in STAT})
            q['recovery']=sum(not db.allowed[db.t[z.ix]] for z in r.trades)
            if w=='mix':
                days=db.t[src.ids]
                active=(days>=a)&(days<b)
                opens=frozenset(src.ids[flag])
                q['openShare']=100*flag[active].mean()
                q['openTrades']=sum(z.ix in opens for z in r.trades)
        emit('rsRouteCash',**meta,mode=k,**q)
        logs.append(np.diff(np.log(r.nav[1:])))
        assert abs(100*np.expm1(logs[-1].sum()/r.length)-m['cagr'])<1.e-6
    return Effects(Family(np.column_stack(logs),meta,tuple(routes),years=r.length))


def study(db):
    series=paths(db,prepare(db))
    extra=replace(recovery_arms(db)['regular'],daily=2)
    groups={}
    for size in SIZES:
        summary(db,series[size],size)
        base=routes(db,series[size],size,'regular')
        menu={'normal':(base,None,PERIODS)}
        if size!=100:menu['fixed']=(routes(db,series[100],size,'regular'),None,['all'])
        else:
            menu['adverse']=(routes(db,series[size],size,'hard'),None,['all','main'])
            menu['withR']=(base,extra,['all','main'])
        for case,(data,arm,periods)in menu.items():
            for p in periods:
                for m in (0,5):
                    for e in ENTRIES:
                        key=dict(case=case,period=p,minute=m,entry=e,size=size)
                        groups.setdefault((case,p),[]).append(accounts(db,data,arm,key))
    for group in groups.values():
        for q in adjusted(group):emit('rsRouteCI',**q)
