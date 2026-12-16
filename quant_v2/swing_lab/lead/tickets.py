"""Conditional purchase orders. The entry day's final volume is never an input."""
from dataclasses import dataclass, replace
import math
import numpy as np

from ..data import SEG, O, C, H, L, RAW, FEE
from ..account import Trade
from ..pullback.outcomes import Outcomes, HIT, STOP, TIME, BROKEN


@dataclass(frozen=True)
class Terms:
    wait: int = 5
    days: int = 10
    stop: float = .04
    gain: float = .08
    reclaim: bool = True
    structural: bool = False
    ratio: float = 0.
    through: float = .001
    slip: float = .001
    extra: float = 0.
    cut: float = .30
    reverse: bool = False
    fail: bool = False
    trail: bool = False

    @property
    def maturity(self):
        return self.wait+self.days-1


BASE = Terms()
CASES = dict(base=BASE,one=replace(BASE,wait=1),three=replace(BASE,stop=.03),
             five=replace(BASE,stop=.05), reverse=replace(BASE,reverse=True),
             fixed=replace(BASE,reclaim=False),structure=replace(BASE,structural=True),
             two=replace(BASE,structural=True,ratio=2.,reclaim=False),
             failed=replace(BASE,fail=True),
             trend=replace(BASE,gain=.30,days=40,stop=.05,trail=True,reclaim=False),
             hard=replace(BASE,slip=.002,through=.002,extra=.002,cut=1.))


@dataclass
class Lines:
    price: np.ndarray
    cap: np.ndarray
    support: np.ndarray
    pivot: np.ndarray


def levels(db,setup,coil):
    e = setup.e
    bars = db.tape[db.lut[e.t[:,None]+np.arange(-4,1),e.sid[:,None]]]
    trigger = (setup.pivot if coil else bars[:,-1,H])*1.001
    limit = np.minimum(trigger*1.015,bars[:,-1,C]*1.05)
    return Lines(trigger,limit,bars[:,:,L].min(1)*.997,setup.pivot)


class Ticket:
    """One end-of-day instruction. Resolve on subsequent single bars only."""
    def __init__(self,db,e,lines,j,terms,quantity=1):
        self.db,self.rule,self.j = db,terms,j
        self.ix,self.k,self.signal = e.ix[j],e.sid[j],e.t[j]
        self.price,self.cap = lines.price[j],lines.cap[j]
        self.support,self.pivot = lines.support[j],lines.pivot[j]
        self.peak = e.peak[j]
        b = db.tape[db.lut[self.signal,self.k]]
        self.seg,self.factor = b[SEG],b[RAW]/b[O]
        self.qty = self.left = quantity
        self.mark = b[C]
        self.reserved = self.cap*self.factor*quantity*(1+terms.slip)*(1+FEE)
        self.t = -1
        self.cost = self.proceeds = 0.
        self.cancel = 'cap' if self.price>self.cap else ''
        self.conflict = self.late = self.lock = self.gap = self.unsure = False
        self.goal = self.risk = 0.
        self.broken = False
        self.pending = ''

    def offer(self,t):
        assert not self.cancel and self.t<0 and self.signal<t<=self.signal+self.rule.wait
        q = self.db.tape[self.db.lut[t,self.k]]
        if (q[SEG]!=self.seg or q[O]<=0 or not math.isclose(q[RAW]/q[O],self.factor,rel_tol=1.e-6)):
            self.cancel = 'adjust'
        elif q[O]>self.cap or q[RAW]>self.cap*self.factor:
            self.cancel = 'gap'
        elif q[O]>=self.price or q[H]>=self.price*(1+self.rule.through):
            if q[O]==q[H]==q[L]:
                self.cancel = 'locked'
                return
            self.late = q[O]<self.price
            self.t = t
            self.basis = max(q[O],self.price)
            self.raw = q[RAW] if not self.late else self.basis*self.factor
            self.mark /= self.basis
            self.best = 1.
            self.risk = self.rule.stop
            if self.rule.structural:
                self.risk = max(.02,min(.06,1-self.support/self.basis))
            self.goal = 1+(self.risk*self.rule.ratio if self.rule.ratio else self.rule.gain)
            if self.rule.reclaim:
                self.goal = max(self.goal,self.peak/self.basis)
            self.cost = self.raw*self.qty*(1+self.rule.slip)*(1+FEE)
            assert self.cost<=self.reserved+.01
        elif q[C]<.94*self.pivot:
            self.cancel = 'lost'
        elif t>=self.signal+self.rule.wait:
            self.cancel = 'expired'

    def update(self,t,last=False):
        assert self.t>=0 and t>=self.t and self.left>0
        b = self.db.tape[self.db.lut[t,self.k]]
        self.broken |= b[SEG]!=self.seg
        r = self.rule
        op,cl,hi,lo = b[O:L+1]/self.basis
        stop = 1-self.risk
        pending = self.pending
        blocked = hi==lo and hi<self.mark*(.86 if self.db.year[t]<=2015 else .72)
        sale,reason = None,''
        if not self.broken:
            if t==self.t and self.late:
                op = 1.
                self.unsure = lo<=stop+1.e-10 and cl>stop+1.e-10
                if r.reverse:
                    lo = min(1.,cl)
            self.best = max(self.best,hi)
            self.mark = cl
            if blocked:
                self.lock = True
                self.pending = 'stop'
            elif pending or op<=stop+1.e-10:
                self.gap = op<stop-1.e-10
                sale,reason = op,pending or 'stop'
            elif op>=self.goal-1.e-10:
                sale,reason = op,'target'
            elif lo<=stop+1.e-10:
                self.conflict = hi>=self.goal*(1+r.through)-1.e-10
                sale,reason = stop,'stop'
            elif hi>=self.goal*(1+r.through)-1.e-10:
                sale,reason = self.goal,'target'
            elif r.fail and cl*self.basis<self.price/1.001:
                self.pending = 'fail'
            elif r.trail and self.best>=1.08:
                if cl*self.basis<=self.db.tape[self.db.lut[t-9:t+1,self.k],C].mean():
                    self.pending = 'trail'
        expiry = t>=self.t+r.days-1
        if sale is None and (last or expiry):
            if self.broken or blocked:
                sale,reason = self.mark*(1-r.cut),'break'
            else:
                sale,reason = cl,('time' if expiry else 'end')
        if sale is not None:
            if reason in ('stop','fail'):
                sale *= 1-r.extra
            self.proceeds = self.qty*self.raw*sale*(1-r.slip)*(1-FEE-self.db.tax[t])
            self.left = 0
            return Trade(self.ix,self.t,t,self.qty,self.cost,self.proceeds,self.best,reason)
        return None


def paths(db,e,lines,rule,selection):
    t = e.t
    n = len(e)
    mature = t+rule.maturity<db.days
    fill = np.zeros(n,bool)
    reason = np.zeros(n,'i1')
    end,entry = np.full(n,-1,int),np.full(n,-1,int)
    goal,net,risk = np.zeros(n),np.full(n,np.nan),np.zeros(n)
    conflict,gap,lock,late,unsure = [np.zeros(n,bool) for _ in range(5)]
    codes = np.full(n,'',dtype='U10')
    for j in np.flatnonzero(selection & mature):
        v = Ticket(db,e,lines,j,rule)
        for i in range(t[j]+1,t[j]+rule.wait+1):
            if v.cancel or v.t>=0:
                break
            v.offer(i)
        if v.cancel:
            codes[j] = v.cancel
            continue
        assert v.t>t[j]
        for i in range(v.t,v.t+rule.days):
            sold = v.update(i)
            if sold:
                break
        assert sold is not None
        fill[j] = True
        codes[j] = sold.reason
        reason[j] = {'stop':STOP,'fail':STOP,'time':TIME,'trail':TIME,
                     'target':HIT,'break':BROKEN}[sold.reason]
        net[j],entry[j],end[j] = sold.pnl,v.t,sold.end
        goal[j],risk[j] = v.goal,v.risk
        late[j],unsure[j],lock[j],conflict[j],gap[j] = v.late,v.unsure,v.lock,v.conflict,v.gap
    res = Outcomes(mature,fill,reason,end,goal,net,conflict,gap,lock,np.where(fill,end-entry+1,0))
    return res,dict(reason=codes,risk=risk,late=late,unsure=unsure,entry=entry)
