"""Sensitivity to one fortunate nearest substitute and the strength of the decline."""
from dataclasses import dataclass
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..features import features
from .hold_points import dashboard
from .execution import plan
from .liquid_scores import flagset
from .liquid_placebo import prepare as reference,replay
from .contest import bands
from .fast import play

REPS=4000
METHODS=('base','actual','value','nearest1','nearest2','nearest3','nearest4','nearest5',
        'ret5','ret20','weight25','weight100','weight200','amount','amount5','priceAmount',
        'weak5','weak20','weakBoth','weakOther','allWeak5','allWeak20','allWeakBoth','allAmount',
        'size','nearestSpread')
DEFLECT={'ret5':(1.,0.,0.),'ret20':(0.,1.,0.),'weight25':(1.,.25,0.),
         'weight100':(1.,1.,0.),'weight200':(1.,2.,0.),'amount':(0.,0.,1.),
         'amount5':(1.,0.,.03),'priceAmount':(1.,.5,.03)}
STRENGTH={'weak5':(1.,0.),'weak20':(0.,1.),'weakBoth':(1.,.5),'weakOther':(1.,.5),
          'allWeak5':(1.,0.),'allWeak20':(0.,1.),'allWeakBoth':(1.,.5),'allAmount':(0.,0.)}


def observations(c):
    z=c.z
    eligible=z.f.only[z.i]&~z.db.allowed[z.t]
    assert not np.any(z.orig&~eligible)
    i=z.i[eligible]
    x=np.column_stack((z.db.x[i,1:3],np.log1p(z.f.value[i]),z.db.x[i,44]))
    for t,row in c.days.items():
        if not row.control and not row.basket and not row.prefix:continue
        for v in row.control+row.basket+row.prefix:
            assert z.db.t[i[v.j]]==t and z.db.sid[i[v.j]]==v.k
    return x


def other_match(row,method,x,s):
    n=len(row.basket)
    if method in STRENGTH:
        pool=row.control if method=='weakOther' else row.control+row.basket
        if not pool:return ()
        u=x[[v.j for v in pool]]
        a,b=STRENGTH[method]
        order=np.lexsort((np.array([v.j for v in pool]),-u[:,2],u[:,0]*a+u[:,1]*b))
        return tuple(pool[j] for j in (order if method.startswith('all') else order[:n]))
    if not n:return ()
    if method=='size':
        idx=np.array([q.j for q in row.control])
        return tuple(row.control[j] for j in np.argsort(-x[idx,3],kind='stable')[:n]) if len(idx) else ()
    if method=='value':return row.control[:n]
    if method=='nearestSpread':
        # Same high positions but ranked by decreasing magnitude of prior decline.
        return tuple(sorted(row.basket,key=lambda q:(x[q.j,0]+.5*x[q.j,1],-x[q.j,2],q.j)))
    fresh=np.ones(len(row.control),bool)
    prefix=np.array([q.j for q in row.control],int)
    nchoice=min(int(method[-1]),5) if method.startswith('nearest') else 1
    vals=[]
    for j,(q,paths) in enumerate(zip(row.basket,row.pools,strict=True)):
        if not fresh.any():
            s[5]+=1
            continue
        for level,pool in enumerate(paths):
            ix=pool[fresh[pool]]
            if len(ix):break
        s[level]+=1
        if len(ix)<nchoice:s[4]+=1
        if method.startswith('nearest'):distance=row.nearest[j][ix]
        else:
            weights=np.asarray(DEFLECT[method])
            diff=(x[prefix[ix],:3]-x[q.j,:3])*weights
            distance=(diff*diff).sum(axis=1)
        selected=nchoice-1 if len(ix)>=nchoice else 0
        choice=ix[np.argsort(distance,kind='stable')[selected]]
        fresh[choice]=False
        vals.append(row.control[choice])
    return tuple(vals)


def alternative(c,x,method):
    s=np.zeros(6,int)
    chosen=Counterparts()
    table=c.data.copy()
    for t,row in c.days.items():
        arm=(() if method=='base' else row.basket if method=='actual'
              else other_match(row,method,x,s))
        orders=row.prefix+arm
        assert len(set(v.k for v in orders))==len(orders)
        if not method.startswith('all') and method!='base':assert len(arm)<=len(row.basket)
        if len(arm):chosen.note(row,arm)
        table[t]=(False,2,orders)
    result=play(table,c.span[0])
    result['cagr']=100*((1.+result['total']/100)**(1./c.years)-1)
    return result,dict(levels=s.tolist(),**vars(chosen))


@dataclass
class Counterparts:
    dates:int=0
    same:int=0
    wanted:int=0
    first:int=0
    second:int=0
    both:int=0
    pairedOrders:int=0
    def note(self,row,arm):
        self.dates+=1
        self.same+=len({s.k for s in arm}&{s.k for s in row.basket})
        self.wanted+=len(arm)
        a={v.k for v in arm[:2]}
        b={v.k for v in row.basket[:2]}
        self.first+=int(bool(b) and row.basket[0].k==arm[0].k)
        self.second+=int(len(b)>1 and len(a)>1 and row.basket[1].k==arm[1].k)
        self.both+=int(a==b)
        self.pairedOrders+=len(a&b)


def review(c,p):
    x=observations(c)
    names=list(METHODS)
    check,_,_=replay(c,'closest')
    curves=[]
    for method in names:
        s,items=alternative(c,x,method)
        if method=='nearest1':np.testing.assert_allclose(check['nav'],s['nav'],rtol=0,atol=1.e-6)
        curves.append(np.diff(np.log(s['nav'])))
        emit('rsMatchBook',period=p,mode=method,meta=items,
            **{k:s[k] for k in ('n','b','r','total','cagr','dd','exposure','win')})
    cols=[('actual',k) for k in names if k!='actual']
    cols+=[('nearest1',k) for k in ('nearest2','nearest3','nearest4','nearest5','base')]
    if p not in ('main','2026'):return
    for metric,row in bands(np.column_stack(curves),names,cols,c.years,60,REPS):
        emit('rsMatchCI',period=p,metric=metric,**row)


def study(db):
    top=prepare(db)
    z=flagset(db,dashboard(db,top),features(db))
    b=plan(db,top,'regular').opening
    for p in ('main','before','middle','recent','2026'):
        c=reference(z,b,z.spans[p])
        review(c,p)
        del c
