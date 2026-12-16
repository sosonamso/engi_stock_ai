"""Optional daily-only T+1 aggregate. No request to an external market service."""
import json
import sys
import traceback
import numpy as np
from ...evaluate import emit
from ...data import FEE
from ..orders import lines,Bid,snap
from .micro import net
from .deployment import capacity
from .nu_inputs import NAMES,DAY,LAST,recent,digest
from .nu_tape import SIZES,require_offline


def value(row,price,entry,size,minute):
    code,board,seg,base,atr,log,ratio,pct=row
    if price is None:return
    m,s,o,h,l,c,v,q=price
    if board!=m or s!=seg or v<=0 or not (0<l<=min(o,c)<=max(o,c)<=h):return
    if not np.isclose(q,ratio,rtol=1.e-6,atol=0.):return
    amount=min(pct*size*1.e6,np.expm1(log)*capacity(minute))
    trigger,limit=map(int,lines(base,0.,0.,board,True,Bid('plus1')))
    if entry=='B':
        bound=base*1.05*1.001
        pay=o*1.001 if o<=base*1.05+1.e-7 else 0.
    elif entry=='touch':
        bound=limit
        pay=0.
        if o<=limit and h>l and h>=trigger and trigger<=limit:
            pay=min(float(snap(max(o,trigger)*1.001,board,True)),limit,h)
            assert trigger<=pay<=limit and l<=pay<=h
    else:raise ValueError('entry')
    quantity=int(np.floor(amount/(bound*(1+FEE))))
    used=pay*quantity*(1+FEE)
    assert 0<=used<=amount+.01
    return dict(wanted=amount,paid=used,trigger=int(o<=limit and h>=trigger),
        eligible=int(pay>0),fill=int(used>0),possible=int(quantity>0),
        ret=net(pay,c)if used else 0.)


def assess(receipt,market):
    if receipt['date']!=LAST or receipt['entry']!=DAY:raise ValueError('date')
    stamp=digest(receipt)
    for size in SIZES:
        for minute in (0,5):
            for entry in ('B','touch'):
                for k in NAMES:
                    orders=receipt['books'][k]
                    if len(orders)!=10:raise ValueError('tickets')
                    entries=[value(w,market.get(w[0]),entry,size,minute)for w in orders]
                    actual=[v for v in entries if v is not None]
                    z=dict(day=DAY,digest=stamp,size=size,minute=minute,entry=entry,model=k,
                        n=len(entries),verified=len(actual))
                    if len(actual)==10:
                        totals={u:sum(q[u]for q in actual) for u in ('wanted','paid','trigger','eligible','fill','possible')}
                        z.update(**{u:totals[u]for u in ('trigger','eligible','fill','possible')},
                            offered=100*totals['wanted']/(size*1.e6),invested=100*totals['paid']/(size*1.e6),
                            used=100*totals['paid']/totals['wanted'])
                        if totals['fill']==10:
                            z.update(mark=sum(q['ret']*q['paid'] for q in actual)/(size*1.e6),
                                average=np.mean([q['ret']for q in actual]))
                    yield z


if __name__=='__main__':
    try:
        require_offline()
        root=recent.folder()
        receipt=json.loads((root/'committed.json').read_text())
        data=json.loads((root/'later.json').read_text())
        for v in assess(receipt,data):emit('rsNuDaily',**v)
        print('LAB_COMPLETE nh_nuverify',flush=True)
    except Exception as exc:
        print('NU_DAILY_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
