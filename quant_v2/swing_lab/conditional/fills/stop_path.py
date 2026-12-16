"""Pure portfolio stress tests. No order API and no per-position output."""
from dataclasses import dataclass,replace
import numpy as np
from ...data import SEG,RAW,C,H,L,O,FEE
from ...account import BASE,Lot,Trade
from ..orders import snap

GUARDS={'guard':1.5,'targetFirst':1.5,'stressLow':1.5,'same':1.0}
EXITS=('standard','two','shallow','none',*GUARDS)
RESERVES={'risk':0.,'one':.01,'buffer':.03,'five':.05}
SIZES=(*RESERVES,'small','smaller')


class Guarded(Lot):
    def exit_condition(self,t,price,age):
        effect=super().exit_condition(t,price,age)
        if effect!='stop':
            self.previous=-1
            return effect
        if self.kind=='none':return ''
        if self.kind in ('two','shallow') and self.previous!=t-1:
            self.previous=t
            if self.kind=='two' or price>=self.stop-.01-1.e-10:return ''
        assert self.alert is None
        self.alert=(t,price)
        return 'stop'

    def check(self,t):
        # Active only from the second session. The original close order
        # has absolute precedence, including when it was delayed.
        if self.kind not in GUARDS or self.broken or self.pending or t<=self.t:return
        db=self.db
        prev,bar=db.tape[db.lut[t-1:t+1,self.k]]
        if prev[SEG]!=self.seg or bar[SEG]!=self.seg or bar[H]<=bar[L]:return
        factor=prev[RAW]/prev[O]
        if abs(bar[RAW]/bar[O]/factor-1.)>1.e-6:return
        basis=self.basis*factor
        percent=1.-(1.-self.stop)*GUARDS[self.kind]
        price=float(snap(percent*basis,self.board,t>=self.boundary,'down'))/basis
        op,hi,lo=(bar[k]/self.basis for k in (O,H,L))
        if price<=0 or op>=1.15-1.e-10 or lo>price+1.e-10:return
        at_open=op<=price+1.e-10
        if not at_open and hi/(1+self.costs.through)>=1.15-1.e-10:
            self.both=True
            if self.kind=='targetFirst':return
        self.gap=at_open
        # Adverse extreme is a deliberately pessimistic price stress,
        # never information used to place a prior order.
        return lo if self.kind=='stressLow' else min(op,price)

    def update(self,t,last):
        x=self.check(t)
        if x is None:return super().update(t,last)
        assert self.left==self.qty
        self.sell(self.left,x,t)
        return Trade(self.ix,self.t,t,self.qty,self.cost,self.proceeds,self.peak,'guard')


@dataclass(frozen=True)
class Managed:
    opening:bool
    boundary:int
    mode:str

    def __call__(self,order,db,t,bar):
        s,j=order.source,order.j
        x=s.y.start
        b=bar.copy()
        if not self.opening:b[RAW],b[O]=x.raw[j],x.raw[j]/x.ratio[j]
        v=Guarded(db,order.ix,t,b,order.qty,BASE,s.classic.costs)
        v.cost=order.qty*x.raw[j]*(1+FEE)
        v.late=not self.opening
        v.previous=-1
        v.alert=None
        v.kind=self.mode
        v.boundary=self.boundary
        v.board=x.board[j]
        v.gap=v.both=False
        return v


def policy(db,s,key):
    if key not in (*EXITS,*SIZES):raise ValueError('unknown comparison')
    mode='standard' if key in SIZES else key
    make=Managed(s.on_fill.at_open,int(np.searchsorted(db.dates,'20230125')),mode)
    c=np.asarray(s.cap)
    if key in RESERVES:c=np.minimum(c,.005/(db.stops[s.ids]+RESERVES[key]))
    if key=='small':c=c*.75
    if key=='smaller':c=c*.55
    return replace(s,cap=c,on_fill=make)


def review(db,s,j,last):
    from .hold_trials import open_lot
    v=open_lot(db,s,j)
    if v is None:return
    for d in range(v.t,last+1):
        z=v.update(d,d==last)
        if z:return v,z
    raise ValueError('incomplete simulation')


def decompose(db,v,z):
    """Everything is a positive loss. A favorable gap has negative sign."""
    assert v.alert is not None and z.reason=='stop' and v.kind=='standard'
    t,cl=v.alert
    assert t<z.end
    op=db.tape[db.lut[z.end,v.k],O]/v.basis
    p=(1-v.stop)*100
    extra=(v.stop-cl)*100
    gap=(cl-op)*100
    actual=-100*z.pnl
    charge=actual-p-extra-gap
    assert extra>=-.00001 and charge>0
    assert np.isclose(z.proceeds,v.qty*v.raw*op*(1-v.costs.slip)*(1-db.tax[z.end]-FEE))
    return [p,extra,gap,charge,actual,actual-p,z.end-t,t-v.t+1,t,cl]

def losses(db,r):
    data=[]
    broken=0
    for z in r.trades:
        if not db.allowed[db.t[z.ix]]:continue
        a=r.nav[z.day-r.t0]
        actual=(z.cost-z.proceeds)/a*100
        budget=z.cost*db.stops[z.ix]/a*100
        data.append((actual,budget,100*z.cost/a,z.reason=='stop',z.reason=='guard',100*z.pnl))
        broken+=z.reason=='break'
    info=dict(count=len(data),broken=broken)
    if len(data)<10:return info
    v,p,ex,exit0,guard,ret=np.asarray(data).T
    n=int(np.ceil(.05*len(v)))
    info.update(weight=ex.mean(),planned=p.mean(),largest=p.max(),
           overPlan=(p>.5+1.e-9).sum(),large=(v>.5+1.e-9).sum(),extreme=(v>1.+1.e-9).sum(),
           badRate=100*np.mean(v>.5+1.e-9),bigRate=100*np.mean(v>1.+1.e-9),
           p95=np.quantile(v,.95),es95=np.sort(v)[-n:].mean(),maxLoss=v.max(),
           atStop=exit0.sum(),atGuard=guard.sum(),stoppedBig=((exit0>0)&(v>.5)).sum(),
           guardBig=((guard>0)&(v>.5)).sum(),deep=(ret<=-8).sum())
    return info


def decomposition(a):
    out=dict(n=len(a))
    if len(a)<10:return out
    p,c,g,h,v,q,delay,age,d,_=np.asarray(a).T
    out.update(days=len(set(d)),line=p.mean(),overshoot=c.mean(),gap=g.mean(),charge=h.mean(),
            realized=v.mean(),excess=q.mean(),over=100*np.mean(q>0),age=age.mean(),
            over3=100*np.mean(q>3),over5=100*np.mean(q>5),late=np.sum(delay>1),
            gapBad=100*np.mean(g>0),gapTail=np.quantile(g,.95),mid=np.median(q),
            tail=np.quantile(q,.95),severe=np.quantile(v,.95),limit=np.max(v))
    return out


def comparison(records,span):
    from ...rebuild.validation import circular_sum
    out=dict(n=len(records))
    if len(records)<10:return out
    d,a,b,age,hit,other,first,ambig,early,tgt=np.array(records).T
    effect=a-b
    out.update(dates=len(set(d)),ordinary=a.mean(),alternative=b.mean(),avoided=np.maximum(effect,0).mean(),
           foregone=-np.minimum(effect,0).mean(),value=effect.mean(),helped=100*np.mean(effect>1.e-7),
           hurt=100*np.mean(effect< -1.e-7),wins=100*np.mean(b>0),reach=hit.sum(),guard=other.sum(),
           alternativeTail=np.quantile(b,.05),tail=np.quantile(a,.05),gapGuards=first.sum(),ties=ambig.sum(),
           saved=age.mean(),altered=early.sum(),targetsLost=tgt.sum())
    cells=np.zeros((span[1]-span[0]+1,2))
    np.add.at(cells,d.astype(int)-span[0],np.column_stack((np.ones(len(d)),effect)))
    for step in (20,60):
        draws=circular_sum(cells,step,4000,67121+step)
        yes=draws[:,0]>0
        if yes.mean()>.95:out['ci'+str(step)]=np.percentile(draws[yes,1]/draws[yes,0],[2.5,97.5])
    return out


class Replay:
    """Reprice an identical share on demand. Reverse portfolios can overlap."""
    def __init__(self,db,s):
        self.db=db
        self.src={k:policy(db,s,k) for k in EXITS}
        self.j={i:j for j,i in enumerate(s.ids)}
        self.cache={}

    def at(self,i,key,end):
        canonical=(i,key,self.db.days-1)
        if i in self.j and self.db.t[i]+20<end:
            if canonical not in self.cache:
                self.cache[canonical]=review(self.db,self.src[key],self.j[i],self.db.days-1)
            a=self.cache[canonical]
            if a is None or a[1].end<end:return a
        tag=(i,key,end)
        if tag not in self.cache:self.cache[tag]=review(self.db,self.src[key],self.j[i],end)
        return self.cache[tag]

    def account(self,r,key,baseline):
        pnl=original=other=0.
        for z in r.trades:
            if not self.db.allowed[self.db.t[z.ix]]:
                other+=z.proceeds-z.cost
                continue
            _,u=self.at(z.ix,'standard',r.last)
            _,v=self.at(z.ix,key,r.last)
            current=u if baseline else v
            assert abs(z.cost-current.cost*z.qty)<.01 and abs(z.proceeds-current.proceeds*z.qty)<.01
            assert z.reason==current.reason and z.end==current.end
            original+=(u.proceeds-u.cost)*z.qty
            pnl+=(v.proceeds-v.cost)*z.qty
        assert abs((original if baseline else pnl)+other-(r.nav[-1]-r.nav[0]))<.1
        return original/1.e6,pnl/1.e6,other/1.e6

    def attribution(self,r,q,key):
        from .attribution import shapley
        a,b,x=self.account(r,key,True)
        c,d,y=self.account(q,key,False)
        s=shapley(a,b,c,d,x,y)
        assert abs(s['delta']-(q.nav[-1]-r.nav[-1])/1.e6)<1.e-6
        return dict(oldDirect=b-a,newDirect=d-c,**s)
