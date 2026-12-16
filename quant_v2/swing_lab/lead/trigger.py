"""Wait for the actual pivot without seeing breakout volume or the close."""
from datetime import date
import math
import numpy as np

from ..account import Lot, BASE, Costs, Result
from ..data import SEG, O, C, RAW, FEE
from ..evaluate import emit
from ..stages import low_atr
from ..shortlist import prepare
from ..pullback.outcomes import play
from ..pullback.book import instructions, gap
from ..rebuild.book import record
from ..rebuild.validation import circular_sum
from .forms import benchmark
from .signals import leadership, coils, retests, inverse
from .statistics import PERIODS, event_summary
from .tickets import Ticket, CASES, levels, paths


def book(db,span,primary,e,lines,orders,terms,ref,more):
    """Persistent instructions have reserved capital but no market exposure.
    Each order is resolved once, on the current bar. No same-day reuse of cash.
    """
    a,b = span
    cost = Costs(slip=terms.slip,through=terms.through,cut=terms.cut)
    money,nav = 1.e8,[1.e8]
    held,waiting,trades,offer,exposure = {},{},[],0,[]
    checked = filled = delayed = canceled = 0
    for t in range(a,b+1):
        names = set(held)|set(waiting)
        free = 10-len(names)
        reserved = sum(v.reserved for v in waiting.values())
        assert free>=0 and money>=reserved-.01
        if free and t>a:
            s = t-1
            unit = min((money-reserved)/free,.10*nav[-1])
            queue = [(u,None) for u in primary[s]]+[(e.ix[j],j) for j in orders[s]]
            for ix,j in queue:
                if len(names)>=10:
                    break
                k = db.sid[ix]
                assert db.t[ix]==s
                if k in names or (j is not None and lines.price[j]>lines.cap[j]):
                    continue
                bar = db.tape[db.lut[s,k]]
                limit = bar[C]*1.05 if j is None else lines.cap[j]
                raw = limit*bar[RAW]/bar[O] if j is None else limit*(bar[RAW]/bar[O])
                amount = min(unit,.005*math.expm1(db.x[ix,44]))
                qty = math.floor(amount/(raw*(1+terms.slip)*(1+FEE)))
                if not qty:
                    continue
                offer += 1
                names.add(k)
                if j is not None:
                    waiting[k] = Ticket(db,e,lines,j,terms,qty)
                    continue
                q = db.tape[db.lut[t,k]]
                if (q[SEG]==bar[SEG] and 0<q[O]<=limit and q[RAW]<=raw and
                        math.isclose(q[RAW]/q[O],bar[RAW]/bar[O],rel_tol=1.e-6)):
                    lot = Lot(db,ix,t,q,qty,BASE,cost)
                    money -= lot.cost
                    held[k] = lot
        for k,v in list(waiting.items()):
            v.offer(t)
            if v.cancel or v.t>=0 or t==b:
                del waiting[k]
                if v.t>=0:
                    money -= v.cost
                    held[k] = v
                    filled += 1
                    delayed += int(v.late)
                else:
                    canceled += 1
                if ref.mature[v.j] and v.signal+terms.maturity<=b:
                    assert (v.t>=0)==ref.fill[v.j] and v.t==more['entry'][v.j]
        assert money >= sum(v.reserved for v in waiting.values())-.01
        assert not (set(held)&set(waiting)) and len(held)+len(waiting)<=10
        exposure.append(1.-money/nav[-1])
        for k,v in list(held.items()):
            sale = v.update(t,t==b)
            if sale:
                trades.append(sale)
                money += sale.proceeds
                if isinstance(v,Ticket) and v.signal+terms.maturity<=b:
                    assert sale.end==ref.end[v.j] and abs(sale.pnl-ref.net[v.j])<1.e-8
                    checked += 1
                del held[k]
        nav.append(money+sum(v.raw*v.left*v.mark for v in held.values()))
    assert not held and not waiting and abs(nav[-1]-1.e8-sum(v.proceeds-v.cost for v in trades))<.1
    years = (date.fromisoformat(db.dates[b])-date.fromisoformat(db.dates[a])).days/365.25
    return (Result(np.array(nav),np.array(exposure),trades,a,b,years,offer,delayed),
            dict(pulls=filled,checked=checked,cancels=canceled,fail=sum(t.reason=='fail' for t in trades)))


def paired(e,mask,opening,out,span,maturity):
    a,b = span
    use = mask & (e.t>=a) & (e.t+max(maturity,10)<=b)
    if not use.any():
        return {}
    x = np.zeros((b-a+1,3))
    np.add.at(x,e.t[use]-a,np.column_stack([np.ones(use.sum()),
              np.nan_to_num(out.net[use]),np.nan_to_num(opening.net[use])]))
    draws = circular_sum(x,20,4000,719901+a)
    kept = draws[draws[:,0]>0]
    diffs = 100*(kept[:,1]-kept[:,2])/kept[:,0]
    sums = 100*x[:,1:].sum(0)/use.sum()
    return dict(pairedOrders=use.sum(),meanOrder=sums,deltaOrder=sums[0]-sums[1],
                orderCI=np.percentile(diffs,[2.5,97.5]))


def study(db):
    tr = leadership(db)
    top = prepare(db)
    low = low_atr(db,top)
    refs = benchmark(db,top,low,prefix='ldPivotBase')
    blank = [[] for _ in top]
    for name,setup in [('coil',coils(db,tr)),('retest',retests(db,tr,inverse(db)))]:
        e = setup.e
        opening = play(db,e)
        lines = levels(db,setup,name=='coil')
        mask = setup.masks['quiet']
        choices = dict(quiet=mask,all=setup.masks['all'],market=setup.masks['market'])
        if name=='coil':
            choices['tight'] = setup.masks['thin']
        orders = instructions(db,e,mask,setup.rank)
        for spec,r in CASES.items():
            full = spec in ('base','hard')
            sel = choices['all'] if full else mask
            out,more = paths(db,e,lines,r,sel)
            for pr in ('dev','test','whole'):
                span = a,b = db.span(*PERIODS[pr])
                for group,use in choices.items():
                    if not full and group!='quiet':
                        continue
                    data = event_summary(e,out,use,span,r.maturity)
                    done = use & (e.t>=a) & (e.t+r.maturity<=b)
                    filled = done & out.fill
                    reasons = {k:(more['reason'][done]==k).sum() for k in
                               ('cap','adjust','gap','locked','expired','lost','fail','trail')}
                    delta = paired(e,use,opening,out,span,r.maturity) if spec=='base' else {}
                    emit('ldTrigger',group=name,case=spec,period=pr,mode=group,**data,**delta,
                         reasons=reasons,ambiguous=(filled&more['unsure']).sum(),
                         intraday=(filled&more['late']).sum(),
                         risk=100*more['risk'][filled].mean() if filled.any() else None)
                if spec not in ('base','fixed','two','trend','failed','reverse'):
                    continue
                for mode,base in [('solo',blank),('B',top),('low',low)]:
                    z,v = book(db,span,base,e,lines,orders,r,out,more)
                    d = gap(z,refs[pr][mode]) if mode!='solo' else {}
                    emit('ldTriggerBook',group=name,period=pr,case=spec,mode=mode,
                         **record(z),**d,**v)
