"""Exit a failed activation only after a close has actually been observed."""
from dataclasses import dataclass,replace
import numpy as np
from ...data import O,RAW,FEE
from ...account import BASE,Lot,Rule
from ...evaluate import emit
from ..ledger import simulate,compare
from ..statistics import period
from .replay import comparable
from .execution import rise,source,bundle
from .friction import PERIODS


@dataclass(frozen=True)
class Terms:
    target:float=1.15
    days:int=20
    stop:float=1.
    fail:str=''
    scale:bool=False


POLICIES=dict(standard=Terms(),tp10=Terms(1.10),tp13=Terms(1.13),tp20=Terms(1.20),
    short=Terms(days=5),ten=Terms(days=10),tight=Terms(stop=.5),trim=Terms(stop=.75),
    first=Terms(fail='trigger'),prior=Terms(fail='prior'),third=Terms(fail='third'),
    fifth=Terms(fail='fifth'),half=Terms(scale=True),quick=Terms(1.10,10,.5),tp10Fail=Terms(1.10,fail='trigger'))


class Managed(Lot):
    def update(self,t,last):
        end=t-self.t+1==self.terms.days
        trade=super().update(t,last or end)
        if trade is not None and end and trade.reason=='end':trade.reason='time'
        return trade

    def exit_condition(self,t,price,age):
        old=super().exit_condition(t,price,age)
        if old:return old
        kind=self.terms.fail
        if kind=='trigger' and age==1 and price<self.line-1.e-10:return 'failed'
        if kind=='prior' and age==1 and price<self.close-1.e-10:return 'failed'
        if kind=='third' and age==3 and price<1.-1.e-10:return 'failed'
        if kind=='fifth' and age==5 and price<1.-1.e-10:return 'failed'
        return ''


@dataclass(frozen=True)
class Create:
    x:object
    terms:Terms
    at_open:bool

    def __call__(self,order,db,t,bar):
        s,j=order.source,order.j
        x=s.y.start
        b=bar.copy()
        if not self.at_open:b[RAW],b[O]=x.raw[j],x.raw[j]/x.ratio[j]
        rule=self.terms
        levels=((1.1,.5),(1.15,1.)) if rule.scale else ((rule.target,1.),)
        lot=Managed(db,order.ix,t,b,order.qty,Rule(levels,stop_factor=rule.stop),s.classic.costs)
        lot.cost=order.qty*x.raw[j]*(1+FEE)
        lot.late=not self.at_open
        lot.terms=rule
        lot.line=self.x.price[j]/lot.raw
        lot.close=self.x.base[j]/lot.raw
        return lot


def entry_plans(a):
    b=comparable(a,np.ones(len(a.ix),bool))
    return {k:{n:replace(b[k],on_fill=Create(a.base,terms,k=='B'))
               for n,terms in POLICIES.items()} for k in ['B','touch']}


def experiment(a,arm,tag):
    db=a.db
    base=entry_plans(a)
    for k,s in [('B',a.opening),('touch',source(a,rise(a)))]:
        span=period(db,'all')
        ref=simulate(db,[s,arm],span)
        same=simulate(db,[base[k]['standard'],arm],span)
        assert len(ref.trades)==len(same.trades)
        np.testing.assert_allclose(ref.nav,same.nav,atol=.01,rtol=1.e-10)
        for code,p in base[k].items():
            r=simulate(db,[p,arm],span)
            failure=[v for v in r.trades if v.reason=='failed']
            d=dict(group=tag,entry=k,mode=code,n=len(failure))
            if len(failure)>=10:d.update(ev=100*np.mean([v.pnl for v in failure]),
                                        holding=np.mean([v.end+1-v.day for v in failure]))
            emit('rsFailure',**d)
    book=bundle({k+'_'+key:v for k,values in base.items() for key,v in values.items()},arm)
    pairs=[('touch_'+n,'B_'+n) for n in POLICIES if n!='standard']
    pairs+=[('touch_'+n,'touch_standard') for n in POLICIES if n!='standard']
    compare(db,book,PERIODS,'postEntry',group=tag,control='B_standard',pairs=pairs,
            curve=('touch_first','touch_tp10','touch_third','B_tp10'))
