"""Split exits and a NEXT-session cost-basis stop on the same fixed nominees."""
from dataclasses import replace
from datetime import date
import math
import numpy as np
from ..account import BASE, Costs, Lot, Result, Trade
from ..data import SEG,O,C,H,L,RAW,FEE
from ..evaluate import emit
from ..joint.accounts import effects
from ..pullback.book import DipLot, instructions
from ..pullback.outcomes import play
from ..rebuild.book import TESTS, Strategy, replay
from ..rebuild.validation import circular_sum
from ..shortlist import prepare
from ..stages import low_atr
from .counter import FIXED
from .explain import costlier
from .overlay import reserve
from .paired import classify
from .repay import NAMES
from .risk import details
from .signals import leadership,retests,inverse

POLICIES=('fixed','time','half','lift','both')


class ProtectiveLot(DipLot):
    def __init__(self,db,ix,day,bar,qty,r,policy):
        super().__init__(db,ix,day,bar,qty,r,0.)
        if policy not in POLICIES or r.lag!=1 or r.reclaim or r.order!='open':
            raise ValueError('requires fixed signal and next opening')
        self.policy=policy
        self.armed=False
        self.tripped=False
        self.split=False

    def sell(self,t,price,n):
        r=self.rule
        assert 0<n<=self.left
        self.proceeds+=self.raw*n*price*(1-r.slip)*(1-FEE-self.db.tax[t])
        self.left-=n

    def update(self,t,last=False):
        q=self.db.tape[self.db.lut[t,self.k]]
        r=self.rule
        self.broken |= q[SEG]!=self.seg
        stop=1. if self.armed and self.policy in ('lift','both') else 1-r.stop
        blocked=False
        reason=''
        if not self.broken:
            op,cl,hi,lo=q[O:L+1]/self.basis
            blocked=hi==lo and hi<self.mark*(.86 if self.db.year[t]<=2015 else .72)
            self.mark=cl
            self.peak=max(self.peak,hi)
            if blocked:
                self.pending=True
            else:
                first=self.pending or op<=stop+1.e-10
                lower=lo<=stop+1.e-10
                opened=op>=self.goal-1.e-10
                # The opening print can resolve an otherwise ambiguous bar.
                upper=opened or (not lower and hi>=self.goal*(1+r.through)-1.e-10)
                if not first and not self.armed and upper:
                    self.armed=True
                    qty=self.qty if self.policy=='fixed' else (
                        self.qty//2 if self.policy in ('half','both') else 0)
                    if qty:
                        self.sell(t,op if opened else self.goal,qty)
                        self.split=qty<self.qty
                        reason='target'
                # Only a stop in force at the OPEN of this day can fire today.
                if self.left and (first or lower):
                    self.tripped=stop==1.
                    self.sell(t,(op if first else stop)*(1-r.extra_stop),self.left)
                    reason='stop'
        if self.left and (last or t-self.t+1>=r.days):
            if self.broken or blocked:
                self.sell(t,self.mark*(1-r.cut),self.left)
                reason='break'
            else:
                self.sell(t,self.mark,self.left)
                reason='time' if t-self.t+1>=r.days else 'end'
        if not self.left:
            return Trade(self.ix,self.t,t,self.qty,self.cost,self.proceeds,self.peak,reason)


def paths(db,e,rule):
    """Two equal shares allow exact leg identities on the whole observed sample."""
    fixed=play(db,e,rule)
    time=play(db,e,replace(rule,gain=100.))
    np.testing.assert_array_equal(fixed.fill,time.fill)
    values=np.full((len(e),len(POLICIES)),np.nan)
    stops=np.zeros(len(e),bool)
    for j in np.flatnonzero(fixed.fill):
        d=e.t[j]+1
        bar=db.tape[db.lut[d,e.sid[j]]]
        for col,tag in enumerate(POLICIES):
            lot=ProtectiveLot(db,e.ix[j],d,bar,2,rule,tag)
            for t in range(d,d+rule.days):
                leg=lot.update(t)
                if leg is not None:break
            assert leg and fixed.hit[j]==lot.armed
            values[j,col]=leg.pnl
            if tag=='lift':stops[j]=lot.tripped
            if tag=='both':assert stops[j]==lot.tripped
            if tag in ('fixed','time'):
                chk=fixed if tag=='fixed' else time
                assert leg.end==chk.end[j] and abs(leg.pnl-chk.net[j])<1.e-9
    v=values[fixed.fill]
    np.testing.assert_allclose(v[:,2],(v[:,0]+v[:,1])*.5,atol=1.e-10)
    np.testing.assert_allclose(v[:,4],(v[:,0]+v[:,3])*.5,atol=1.e-10)
    return fixed,100*values,stops


def stats(db,e,choices,span,pr,case,trial):
    fixed,val,triggered=trial
    a,b=span
    seen=(e.t>=a)&(e.t+20<=b)&fixed.mature
    bank={}
    for tag in NAMES:
        use=seen&choices[tag]&fixed.fill
        n=use.sum()
        if n<10:continue
        v=val[use]
        u=v[:,1]
        chosen=seen&choices[tag]
        for col,k in enumerate(POLICIES):
            x=v[:,col]
            win=x>0
            delta=np.column_stack([x-u,100.*(win.astype(float)-(u>0))])
            emit('ldProtect',period=pr,case=case,mode=tag,exit=k,n=n,orders=chosen.sum(),
                 dates=len(np.unique(e.t[use])),ev=x.mean(),orderEV=x.sum()/chosen.sum(),
                 median=np.median(x),worst=x.min(),wins=win.sum(),win=100*win.mean(),
                 winamt=x[win].mean() if win.any() else None,
                 lossamt=-x[~win].mean() if (~win).any() else None,
                 saved=(win&(u<=0)).sum(),forfeit=(~win&(u>0)).sum(),
                 reached=fixed.hit[use].sum(),red=(fixed.hit[use]&~win).sum(),
                 lifted=triggered[use].sum() if k in ('lift','both') else 0,
                 better=(x-u>1.e-8).sum(),worse=(u-x>1.e-8).sum(),
                 difference=delta.mean(0),
                 trimmed=[np.sort(x)[:-j].mean() for j in (1,3,5,10) if n>j])
            if k=='time':continue
            z=np.zeros((b-a+1,3))
            np.add.at(z,e.t[use]-a,np.column_stack([np.ones(n),delta]))
            bank[(tag,k)]=z
    if not bank:return
    raw=np.stack(list(bank.values()),axis=1)
    def mean(m):return m[...,1:]/m[...,:1]
    obs=mean(raw.sum(0))
    for block in (20,60):
        draw=circular_sum(raw.reshape(len(raw),-1),block,5000,a+11351+block).reshape(5000,len(bank),3)
        valid=(draw[:,:,0]>0).all(1)
        if valid.sum()<4500:continue
        x=mean(draw[valid])
        sd=x.std(0,ddof=1)
        err=np.quantile((abs(x-obs)/np.maximum(1.e-8,sd)).max((1,2)),.95)*sd
        for i,(m,k) in enumerate(bank):
            if m not in ('main','core'):continue
            emit('ldProtectCI',period=pr,case=case,mode=m,exit=k,block=block,point=obs[i],
                 lo=obs[i]-err[i],hi=obs[i]+err[i],estimates=obs.size,
                 interval=np.percentile(x[:,i],[2.5,97.5],axis=0))

def mixed(db,span,top,e,orders,rule,policy):
    """Integer-share cash book. Receipts enter cash after the day has been booked."""
    a,b=span
    live={}
    cash=1.e8
    nav=[cash]
    usage=[]
    trades=[]
    pulls=[]
    costs=Costs(slip=rule.slip,through=rule.through,cut=rule.cut)
    offered=offers=split=lifted=armed=0
    for t in range(a,b+1):
        s=t-1
        slots=10-len(live)
        if slots and s>=a:
            unit=cash/slots
            busy=set(live)
            has=sum(isinstance(x,ProtectiveLot) for x in live.values())
            assert has<=1
            n=9-len(live)+has
            queue=[]
            for i in top[s]:
                if len(queue)>=n:break
                if db.sid[i] not in busy:
                    busy.add(db.sid[i])
                    queue.append((i,False))
            if not has:
                for j in orders[s]:
                    if e.sid[j] not in busy:
                        queue.append((e.ix[j],True))
                        offers+=1
                        break
            assert len(queue)<=slots
            for i,side in queue:
                k=db.sid[i]
                assert db.t[i]==s and k not in live
                p=db.tape[db.lut[s,k]]
                limit=p[C]*(1+(rule.cap if side else .05))
                raw=limit*(p[RAW]/p[O]) if side else limit*p[RAW]/p[O]
                size=min(unit,.10*nav[-1],.005*math.expm1(db.x[i,44]))
                qty=math.floor(size/(raw*(1+rule.slip)*(1+FEE)))
                assert qty>=1
                offered+=1
                bar=db.tape[db.lut[t,k]]
                if (bar[SEG]!=p[SEG] or not 0<bar[O]<=limit or bar[RAW]>raw
                        or not math.isclose(p[RAW]/p[O],bar[RAW]/bar[O],rel_tol=1.e-6)):continue
                if side:lot=ProtectiveLot(db,i,t,bar,qty,rule,policy)
                else:lot=Lot(db,i,t,bar,qty,BASE,costs)
                cash-=lot.cost
                live[k]=lot
        assert cash>=-.01 and len(live)<=10
        usage.append(1-cash/nav[-1])
        for k,lot in list(live.items()):
            old=lot.proceeds
            done=lot.update(t,t==b)
            cash+=lot.proceeds-old
            if done:
                trades.append(done)
                if isinstance(lot,ProtectiveLot):
                    pulls.append(done)
                    split+=int(lot.split)
                    armed+=int(lot.armed)
                    lifted+=int(lot.tripped)
                del live[k]
        marked=cash+sum(v.raw*v.left*v.mark for v in live.values())
        nav.append(marked)
    assert not live and abs(nav[-1]-nav[0]-sum(x.proceeds-x.cost for x in trades))<.05
    years=(date.fromisoformat(db.dates[b])-date.fromisoformat(db.dates[a])).days/365.25
    book=Result(np.asarray(nav),np.asarray(usage),trades,a,b,years,offered)
    info=dict(pulls=len(pulls),nominated=offers,split=split,raised=lifted,armed=armed,
              pos=sum(x.pnl>0 for x in pulls),amount=sum(x.proceeds-x.cost for x in pulls))
    return book,info


def ledgers(db,e,selection,rank,plans,pr,span,case,rule):
    bids=instructions(db,e,selection,rank)
    books={}
    pairs=[]
    for name,top in plans.items():
        ref=replay(db,Strategy(top),span,TESTS['strict' if case=='base' else 'capped'])
        books[name]=ref
        emit('ldProtectBook',period=pr,case=case,mode=name,exit='base',pulls=0,amount=0,**details(ref))
        for k in POLICIES:
            r,attrs=mixed(db,span,top,e,bids,rule,k)
            if k in ('fixed','time'):
                old=rule if k=='fixed' else replace(rule,gain=100.)
                check,info=reserve(db,span,top,e,bids,old,play(db,e,old))
                np.testing.assert_allclose(check.nav,r.nav,atol=.001,rtol=1.e-10)
                assert attrs['pulls']==info['pulls']
                assert abs(attrs['amount']-info['amount'])<.01
            emit('ldProtectBook',period=pr,case=case,mode=name,exit=k,**attrs,**details(r))
            label=name+'_'+k
            books[label]=r
            pairs.append((label,name))
            if k!='time':pairs.append((label,name+'_time'))
    arrays=np.column_stack([np.log1p(r.series()) for r in books.values()])
    for d in (20,60):
        for v in effects(arrays,r.length,list(books),pairs,d,5000):
            emit('ldProtectBookCI',period=pr,case=case,block=d,**v)


def study(db):
    tr=leadership(db)
    p=retests(db,tr,inverse(db))
    core,picks,_=classify(db,tr,p)
    e=p.e.subset(core)
    top=prepare(db)
    plans=dict(B=top,low=low_atr(db,top))
    for case,r in [('base',FIXED),('hard',costlier(FIXED))]:
        x=paths(db,e,r)
        for name,years in [('test',(2024,2026)),('since',(2020,2026)),('prior',(2020,2023))]:
            span=db.span(*years)
            stats(db,e,picks,span,name,case,x)
            ledgers(db,e,picks['main'],p.rank[core],plans,name,span,case,r)
