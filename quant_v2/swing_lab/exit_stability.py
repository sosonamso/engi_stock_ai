"""Starting-date sensitivity and exact same-entry first-passage diagnostics.

These overlapping windows describe sensitivity to portfolio initial conditions.
They are not independent trials. Hold the ranking, sizing, stop and costs fixed.
"""
import numpy as np
from .account import Lot, STANDARD, simulate
from .stages import STAGES, execute, check_b, low_atr, gated
from .vintage import COMPARE, DECAY
from .research import fit_years, context
from .evaluate import emit

FIELDS = ['cagr','dd','win','avg','n','exposure']


def monthly_windows(dates, start, end, size):
    """Include only starts with the whole horizon in the archive."""
    return [(t,t+size-1) for t in range(start,end-size+2)
            if t == start or dates[t][:6] != dates[t-1][:6]]


def passage(db, ref, mode):
    assert mode in ('all10','all13')
    hits = []
    for tr in ref.trades:
        t,j = tr.day,tr.ix
        lot = Lot(db,j,t,db.tape[db.lut[t,db.sid[j]]],tr.qty,STAGES[mode],STANDARD)
        for s in range(t,tr.end+1):
            out = lot.update(s,s==ref.last)
            if out:
                break
        assert out is not None and out.end <= tr.end
        if out.reason != 'target':
            assert tr.reason != 'target' and abs(tr.pnl-out.pnl)<1.e-10
            continue
        hits.append((tr.pnl,out.pnl,tr.reason=='target',tr.end-out.end,tr.reason=='end'))
    if not hits:
        return dict(n=len(ref.trades),hit=0)
    old,new,follow,days,end = np.array(hits).T
    diff = new-old
    return dict(n=len(ref.trades),hit=len(old),follow=follow.sum(),loss=(old<=0).sum(),
                followPct=100*follow.mean(),old=100*old.mean(),new=100*new.mean(),
                savedDays=days.mean(),truncated=end.sum(),
                improved=(diff>1.e-9).sum(),reduced=(diff< -1.e-9).sum(),
                uplift=100*np.maximum(diff,0).sum()/len(ref.trades),
                haircut=100*np.minimum(diff,0).sum()/len(ref.trades))


def rolling(db,orders,slots,windows,rule):
    out = []
    for span in windows:
        m = simulate(db,orders,None,rule=rule,slots=slots,span=span).metrics()
        out.append([m[k] for k in FIELDS])
    return out


def starts(db):
    db.train_b(first=2016,decay=DECAY)
    top = db.top(db.base)
    safe = low_atr(db,top)
    check_b(execute(db,top,'main'))
    pred,_,_ = fit_years(db,[('ctx',context,(64,32,16),3,False)],first=2016)
    p = pred['ctx'][:,0]
    high = [bool(row) and p[row].max()>=.60 for row in top]
    smooth = sum(db.windows[k] for k in DECAY)/len(DECAY)
    choices = {'B':(top,10),'safe':(safe,10),'timing':(gated(safe,high),10),
               'recent5':(db.top(db.windows['H2.5'],n=5),5),
               'recent6':(db.top(smooth,n=6),6)}
    lo,hi = db.span(*COMPARE['long'])
    sets = {str(k):monthly_windows(db.dates,lo,hi,k) for k in (252,504,756)}
    for w in ['long','main']:
        start,_ = db.span(*COMPARE[w])
        sets[w] = [(t,hi) for t in range(start,start+63,5)]
    for name,(orders,slots) in choices.items():
        for w in ('long','main','full'):
            for test in ('std','mature'):
                ref = execute(db,orders,w,test,slots=slots)
                for mode in ('all13','all10'):
                    emit('passage',group=name,period=w,test=test,mode=mode,
                         **passage(db,ref,mode))
        for k,spans in sets.items():
            for mode,rule in STAGES.items():
                values = rolling(db,orders,slots,spans,rule)
                emit('rollingExit',group=name,mode=mode,span=k,fields=FIELDS,
                     starts=[db.dates[a]for a,b in spans],
                     ends=[db.dates[b]for a,b in spans],values=values)
