"""Bound sale delay after a price interruption. A reserve is not a cash fill."""
import math
from collections import Counter
from ...data import O,H,L,C,SEG,RAW
from ...account import Trade
from .break_data import kind,previous,restored,ZERO,OTHER,GONE,BASIS,CHANGED


DIAG={ZERO:'zero',OTHER:'other',GONE:'absent',BASIS:'basis',CHANGED:'changed'}


class Frozen:
    def __init__(self,lot,monitor):
        self.base=lot
        self.guard=monitor
        self.confirmed=None
        self.first=None
        self.checked=False

    def __getattr__(self,k):return getattr(self.base,k)

    def done(self,t,value,why):
        a=self.base
        a.left=0
        return Trade(a.ix,a.t,t,a.qty,a.cost,value,a.peak,why)

    def update(self,t,last):
        q=self.guard
        a=self.base
        db=a.db
        bar=db.tape[db.lut[t,a.k]]
        if self.first is None:
            if bar[SEG]==a.seg:return a.update(t,last)
            assert a.qty==a.left and a.proceeds==0. and t>a.t
            self.first=t
            self.hold=a.mark*(1.-q.cut)
            self.mark=self.hold
            q.book['n']+=1
            q.book[DIAG[kind(db,q.data,a.k,t)]]+=1
        q.book['days']+=1
        if not self.checked and bar[SEG]>0:
            self.checked=True
            delta=t-self.first
            q.book['seen']+=1
            for wait in (5,20,60):
                if delta<=wait:q.book['by'+str(wait)]+=1
            changes=restored(db,q.data,a.k,self.first,t,q.mode=='wide')
            q.book['eligible']+=int(changes>0)
            if changes>0 and q.mode!='locked':
                self.units=int(math.floor(a.qty*changes+1.e-8))
                if self.units>0:
                    self.confirmed=t
                    self.new=bar[SEG]
                    self.basis=bar[RAW]/bar[O]
                    self.mark=self.units*bar[C]*self.basis/(a.qty*a.raw)
                    q.book['confirmed']+=1
        elif self.confirmed is not None:
            if bar[SEG]!=self.new or not math.isclose(bar[RAW]/bar[O],self.basis,rel_tol=1.e-6):
                q.book['another']+=1
                self.confirmed=None
                self.mark=self.hold
            elif bar[H]>bar[L]:
                price=self.units*bar[RAW]
                net=price*(1.-a.costs.slip)*(1.-db.tax[t]-q.fee)
                q.book['sold']+=1
                return self.done(t,net,'resumption')
            else:
                self.mark=self.units*bar[C]*self.basis/(a.qty*a.raw)
                q.book['flat']+=1
        if last:
            q.book['reserved']+=1
            return self.done(t,self.hold*a.qty*a.raw,'reserve')
        return None


class Guard:
    def __init__(self,source,data,mode,cut):
        from ...data import FEE
        if mode not in ('locked','strict','wide') or not 0<=cut<=1:raise ValueError('scenario')
        self.fee=FEE
        self.open=source.on_fill
        self.mode=mode
        self.data=data
        self.cut=cut
        self.book=Counter()

    def create(self,*args):
        lot=self.open(*args)
        return Frozen(lot,self) if lot is not None else None

    def summary(self):
        u=self.book
        assert u['n']==u['sold']+u['reserved']
        assert u['n']==sum(u[x] for x in DIAG.values())
        return {k:int(u[k]) for k in ['n',*DIAG.values(),'days','seen','by5','by20','by60',
            'confirmed','another','sold','reserved','eligible','flat']}
