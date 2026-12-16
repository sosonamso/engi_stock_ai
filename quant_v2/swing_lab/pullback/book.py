"""Cash account and independent, scalar reconstruction of pullback exits."""
from datetime import date
import math
import numpy as np

from ..account import BASE, Costs, Lot, Result, Trade
from ..data import SEG, O, C, H, L, RAW, FEE
from ..evaluate import emit
from ..rebuild.book import Strategy, Execution, replay, record
from ..rebuild.settlement import reconcile
from ..rebuild.validation import circular_sum
from ..shortlist import prepare
from .outcomes import PRIMARY, play
from .report import masks, WINDOWS, STRESS


class DipLot:
    def __init__(self,db,ix,t,bar,qty,rule,high,late=False):
        self.late = late
        self.db,self.ix,self.t,self.rule = db,ix,t,rule
        self.k,self.seg = db.sid[ix],bar[SEG]
        self.basis,self.raw = bar[O],bar[RAW]
        self.left = self.qty = qty
        self.cost = self.raw*qty*(1+rule.slip)*(1+FEE)
        self.proceeds = 0.
        self.goal = max(1.+rule.gain,high*(1.001 if rule.require_peak else 1.)/self.basis
                        if rule.reclaim else 0.)
        self.mark = db.tape[db.lut[t-1,self.k],C]/self.basis
        self.peak = 1.
        self.broken = self.pending = False

    def update(self,t,last):
        q = self.db.tape[self.db.lut[t,self.k]]
        r = self.rule
        expiry = t-self.t+1 >= r.days
        self.broken |= q[SEG] != self.seg
        blocked = False
        price, reason = None, ''
        if not self.broken:
            op,close,hi,lo = q[O:L+1]/self.basis
            blocked = hi == lo and hi < self.mark*(.86 if self.db.year[t] <= 2015 else .72)
            if self.late and t==self.t:
                op = 1.
                if not r.favorable_entry:
                    hi = max(1.,close)
            self.mark = close
            self.peak = max(self.peak,hi)
            stop = 1-r.stop
            if blocked:
                self.pending = True
            elif self.pending or (not r.close_stop and op <= stop+1e-10):
                price,reason = op*(1-r.extra_stop),'stop'
            elif op >= self.goal-1e-10:
                price,reason = op,'target'
            else:
                win = hi >= self.goal*(1+r.through)-1e-10
                if not r.close_stop and lo<=stop+1e-10 and not (win and r.best_order):
                    price,reason = (lo if r.worst_bar else stop)*(1-r.extra_stop),'stop'
                elif win:
                    price,reason = self.goal,'target'
                elif r.close_stop and close <= stop+1e-10:
                    self.pending = True
        if price is None and (expiry or last):
            if self.broken or blocked:
                price,reason = self.mark*(1-r.cut),'break'
            else:
                price,reason = self.mark,('time' if expiry else 'end')
        if price is not None:
            self.left = 0
            self.proceeds = (self.qty*self.raw*price*(1-r.slip)*(1-FEE-self.db.tax[t]))
            return Trade(self.ix,self.t,t,self.qty,self.cost,self.proceeds,self.peak,reason)
        return None


def instructions(db,e,selection,score):
    days = [[] for _ in range(db.days)]
    for i in np.flatnonzero(selection):
        days[e.t[i]].append(i)
    for row in days:
        row.sort(key=lambda j:(-score[j],-db.x[e.ix[j],44],e.ix[j]))
    return days


def simulate(db,span,top,e,picks,order,rule=PRIMARY,checks=None,capital=1.e8):
    """Slots and quantities fixed at the prior close; no late substitutions."""
    if rule.lag != 1 or rule.order not in ('open','limit'):
        raise ValueError('next-day opening or limit only')
    bcost = Costs(slip=rule.slip, through=rule.through, cut=rule.cut)
    a,b = span
    cash,nav = capital,[capital]
    legs,usage,book = [],[],{}
    offered = verified = 0
    late_fills = 0
    dip = {}
    for t in range(a,b+1):
        slots = 10-len(book)
        s = t-1
        if s >= a and slots:
            available = cash/slots
            b_list = [(ix,None) for ix in top[s]] if order!='dip' else []
            p_list = [(e.ix[j],j) for j in picks[s]] if order!='B' else []
            queue = p_list+b_list if order=='first' else b_list+p_list
            names = set(book)
            reserved = 0
            for ix,j in queue:
                if reserved==slots:
                    break
                assert db.t[ix]==s
                k = db.sid[ix]
                if k in names:
                    continue
                p = db.tape[db.lut[s,k]]
                bid = j is not None and rule.order=='limit'
                limit = p[C]*(1-rule.discount) if bid else p[C]*(1+(rule.cap if j is not None else .05))
                raw = limit*p[RAW]/p[O] if j is None else limit*(p[RAW]/p[O])
                size = min(available,cash,.10*nav[-1],.005*math.expm1(db.x[ix,44]))
                qty = math.floor(size/(raw*(1+rule.slip)*(1+FEE)))
                if qty < 1:
                    continue
                names.add(k)
                offered += 1
                reserved += 1
                q = db.tape[db.lut[t,k]]
                ceiling = p[C]*(1+rule.cap) if bid else limit
                raw_ceiling = ceiling*(p[RAW]/p[O]) if bid else raw
                fill = (q[SEG] == p[SEG] and 0 < q[O] <= ceiling and q[RAW] <= raw_ceiling and
                        math.isclose(q[RAW]/q[O],p[RAW]/p[O],rel_tol=1.e-6))
                late = bid and q[O]>limit
                if late:
                    fill = fill and q[L]<=limit*(1-rule.through)
                    q = q.copy()
                    q[O],q[RAW] = limit,raw
                if j is not None and checks is not None and checks.mature[j]:
                    assert fill == checks.fill[j]
                if not fill:
                    continue
                if j is None:
                    lot = Lot(db,ix,t,q,qty,BASE,bcost)
                else:
                    lot = DipLot(db,ix,t,q,qty,rule,e.peak[j],late)
                    dip[ix] = j
                    late_fills += int(late)
                assert lot.cost <= size+.01
                cash -= lot.cost
                book[k] = lot
        usage.append(1-cash/nav[-1])
        assert cash>=-.01 and len(book)<=10
        for k,lot in list(book.items()):
            tr = lot.update(t,t==b)
            if tr is None:
                continue
            if tr.ix in dip and checks is not None and tr.day+rule.days-1<=b:
                j = dip[tr.ix]
                assert tr.end==checks.end[j] and abs(tr.pnl-checks.net[j])<1.e-8
                assert (tr.reason=='target')==checks.hit[j]
                verified += 1
            legs.append(tr)
            cash += tr.proceeds
            del book[k]
        nav.append(cash+sum(v.raw*v.left*v.mark for v in book.values()))
    assert not book and abs(nav[-1]-capital-sum(v.proceeds-v.cost for v in legs))<.1
    years = (date.fromisoformat(db.dates[b])-date.fromisoformat(db.dates[a])).days/365.25
    r = Result(np.asarray(nav),np.asarray(usage),legs,a,b,years,offered,late_fills)
    chosen = [u for u in legs if u.ix in dip]
    data = dict(pulls=len(chosen),checked=verified,pullWon=sum(u.reason=='target' for u in chosen),
                pullMoney=sum(u.proceeds-u.cost for u in chosen)/capital*100,
                deep=sum(u.pnl<=-.06 for u in legs))
    return r,data


def gap(r,base):
    logs = np.log1p(np.stack([base.series(),r.series()],axis=1))
    sims = circular_sum(logs,20,5000,4147+r.t0)
    delta = np.diff(100*np.expm1(sims/base.length),axis=1)[:,0]
    return dict(delta=100*np.diff(np.expm1(logs.sum(0)/base.length))[0],
                interval=np.percentile(delta,[2.5,97.5]))


def comparison(db,r,tag):
    top = prepare(db)
    select = masks(db,r)
    active = ['all','q90','p55','p40','strong','q95']
    lists = {key:instructions(db,r.e,select[key],r.raw['joint'][:,0] if key not in ('all','strong')
                              else np.zeros(len(r.e))) for key in active}
    for case,rule in [('std',PRIMARY),('hard',STRESS['hard']),
                      ('stop3',STRESS['stop3']),('stop5',STRESS['stop5']),('close',STRESS['close'])]:
        checks = r.out if case=='std' else play(db,r.e,rule)
        for period in (WINDOWS if case=='std' else ('test','whole')):
            span = db.span(*WINDOWS[period])
            ref,data = simulate(db,span,top,r.e,lists['all'],'B',rule,checks)
            if case in ('std','hard'):
                spec = Execution(Costs(slip=rule.slip,through=rule.through,cut=rule.cut),.05,.005)
                control = replay(db,Strategy(top),span,spec)
                reconcile(db,control,spec)
                np.testing.assert_allclose(ref.nav,control.nav,rtol=1.e-10,atol=.001)
                emit('pbBook',group=tag,case=case,period=period,mode='B',**record(ref),**data)
            for key in active if case=='std' else ('all','q90','p55'):
                for order in (('dip','last','first') if key in ('q90','p55') and case in ('std','hard')
                              else ('dip',)):
                    z,stats = simulate(db,span,top,r.e,lists[key],order,rule,checks)
                    if order!='dip' and not any(lists[key][span[0]:span[1]]):
                        np.testing.assert_array_equal(z.nav,ref.nav)
                    context = gap(z,ref) if order!='dip' else {}
                    emit('pbBook',group=tag,case=case,period=period,mode=order+'_'+key,
                         **record(z),**stats,**context)
