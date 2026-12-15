"""Independent reconstruction from fills, before any release of comparison results."""
import math
import numpy as np

from ..data import SEG,O,C,H,L,RAW,FEE,HOLD
from ..evaluate import emit


def liquidation(db,tr,end,clock,costs):
    """Re-price a single all-or-nothing purchase from the archived bars.

    No use of the simulator's holding, mark, pending state or its exit reason.
    Validate the cost, size, fill and the stream of remaining daily market values.
    """
    t=tr.day
    sid=db.sid[tr.ix]
    anchor=db.tape[db.lut[t,sid]]
    entry=anchor[RAW]
    qty=tr.qty
    gross=entry*qty
    cost=gross*(1+costs.slip)*(1+FEE)
    assert abs(cost-tr.cost)<1.e-4 and db.t[tr.ix]==t-costs.lag
    threshold=(1-db.stops[tr.ix])*anchor[O]
    profit=1.15*anchor[O]
    marks=[]
    last=anchor[O]
    reason=''
    for current in range(t,end+1):
        age=current-t+1
        bar=db.tape[db.lut[current,sid]]
        broken=bar[SEG]!=anchor[SEG]
        if broken:
            # Valuation is frozen until mandatory settlement.
            sold=min(end,max(current,t+HOLD-1))
            marks.extend([gross*last/anchor[O]]*(sold-current))
            value=last*(1-costs.cut)
            reason='break'
            break
        op,cl,hi,lo=bar[O:L+1]
        locked=(hi==lo and hi<.72*last and current!=end)
        if not locked:
            sold=current
            if reason:
                value=op
                break
            if max(op,hi/(1+costs.through))>=profit-1.e-10*anchor[O]:
                value=max(profit,op)
                reason='target'
                break
            if age>=HOLD or current==end:
                value=cl
                reason='time' if age>=HOLD else 'end'
                break
            if cl<=threshold+1.e-10*anchor[O]:
                reason='stop'
            elif clock is not None and age>=clock:
                reason='rotate'
        last=cl
        marks.append(gross*cl/anchor[O])
    fees=FEE+db.tax[sold]
    factor=1-fees-costs.slip if broken else (1-costs.slip)*(1-fees)
    proceeds=gross*value/anchor[O]*factor
    assert len(marks)==sold-t and sold==tr.end and reason==tr.reason
    assert abs(tr.proceeds-proceeds)<1.e-4
    return cost,proceeds,marks


def reconcile(db,result,execution,recovery=None):
    t0,end=result.t0,result.last
    flows=np.zeros_like(result.nav)
    flows[0]=result.nav[0]
    equity=np.zeros_like(result.nav)
    occupancy=np.zeros_like(result.nav)
    busy=set()
    checked=0
    for lot in result.trades:
        a,b=lot.day-t0+1,lot.end-t0+1
        clock=10 if recovery is not None and recovery[db.t[lot.ix]] else None
        cost,proceeds,marks=liquidation(db,lot,end,clock,execution.costs)
        for i in range(a,b+1):
            token=(i,db.sid[lot.ix])
            assert token not in busy
            busy.add(token)
        occupancy[a:b+1]+=1
        flows[a]-=cost
        flows[b]+=proceeds
        equity[a:b]+=marks
        checked+=1
    actual=np.cumsum(flows)+equity
    assert occupancy.max()<=10 and np.cumsum(flows).min()>-.01
    np.testing.assert_allclose(actual,result.nav,rtol=0,atol=.001)
    return dict(n=checked,gap=np.max(np.abs(result.nav-actual)),slots=occupancy.max())


def breakdown(db,r,st,period,mode,test):
    """Split by signal, not settlement, with a common state assignment for B."""
    weak=(st['slow']<.45)&(st['delta']>0)
    broad=(st['slow']>.65)&(st['fast']>=.5)
    all_rows=np.array([db.t[u.ix] for u in r.trades],int)
    pnl=np.array([u.pnl*100 for u in r.trades])
    w=np.array([u.cost/r.nav[u.day-r.t0] for u in r.trades])
    turnover=np.expm1([db.x[u.ix,44] for u in r.trades])
    cash=np.array([u.cost for u in r.trades])
    risk=np.array([db.stops[u.ix] for u in r.trades])
    groups={'weak':weak[all_rows], 'strong':broad[all_rows],
            'other':~(weak|broad)[all_rows], 'under5b':turnover<5.e9,
            'over5b':turnover>=5.e9, 'maxStop':risk>=.12}
    detail={}
    for label,use in groups.items():
        if use.sum()<10:continue
        x=pnl[use]
        detail[label]=[len(x),100*(x>0).mean(),x.mean(),np.mean(w[use])*100,
                       (x*w[use]).sum()/r.length]
    q=[10,50,90,99]
    # A wealth-equivalent stock concentration diagnostic without disclosing identities.
    g=np.bincount([db.sid[u.ix] for u in r.trades],weights=pnl*w)
    day=np.bincount(all_rows,weights=pnl*w)
    def best_fraction(values):
        return 100*np.sort(values)[-10:].sum()/np.maximum(values,0).sum() if (values>0).any() else None
    emit('fOrigin',mode=mode,test=test,period=period,detail=detail,
         nNames=len(set(db.sid[u.ix] for u in r.trades)),
         topTen=best_fraction(g),topTenDates=best_fraction(day),
         part=100*np.percentile(cash/turnover,q),overCap=(cash/turnover>.005).sum(),
         size=np.percentile(cash,q),adv=np.percentile(turnover,q))
