"""Research only. Fixed B orders and counterfactuals. Emit aggregate results only."""
import csv
import io
import json
import os
import sys
import traceback
from collections import deque
from pathlib import Path
import numpy as np


def contraction(series):
    close, spread, vol = np.asarray(series).T
    return (close[-1] > close[-50:].mean() > close[-70:-20].mean()
            and spread[-6:-1].mean() < spread[-21:-6].mean()
            and vol[-6:-1].mean() < vol[-21:-6].mean())


def restore():
    import swing_data as sd
    books = json.loads(Path('industries.json').read_text())
    trail, groups, side = {}, {}, {}

    def reader(day, payload, arr):
        frame, names = sd.frame(day, payload, arr)
        if not '20180801' <= day <= '20261211':
            return frame, names
        raw = csv.reader(io.StringIO(payload.decode()))
        next(raw)
        volumes = {(int(r[1]=='KOSDAQ'), r[2].encode()):float(r[22])
                   for r in raw if r[12]=='OK'}
        for key, px in frame[1].items():
            if px:
                _, _, c, h, l, _ = px
                if key not in trail:
                    trail[key] = deque(maxlen=70)
                trail[key].append((c, (h-l)/c, volumes[key]))
        if day >= '20190101':
            book = books.get(max((s for s in books if s <= day), default=''), {})
            rows = []
            for j, key in enumerate(frame[2]):
                ref = book.get(key[1].decode())
                group = -1
                if ref and ref[0].replace(' ','') == names[key].replace(' ',''):
                    group = groups.setdefault(ref[1], len(groups))
                # Every eligible name has 252 continuous observations.
                if len(trail[key]) != 70:
                    raise ValueError('window')
                rows.append((group, frame[3][j,26] >= 0, contraction(trail[key])))
            side[day] = np.asarray(rows, dtype=np.int32)
        return frame, names

    sd.build(sd.ic.stream(sd.Draft(), os.environ['KRX_TOKEN'].strip(), reader=reader), books)
    np.savez('followup.npz', **side)


def account(bars, orders, atr, cap, tax, features, window, mode, slip=.0005, cut=.3, lag=1, limit=None):
    start, end, power = window
    book = {}
    cash = nav = peak = 1e8
    dd = exposure = 0.
    trades, curve = [], []
    fee = .00015
    skips = halves = 0
    for t in range(start, end+1):
        s = t-lag
        if s >= start and cap[s] and len(book) < 10:
            slot = min(nav/10, cash/(10-len(book)))
            for j,k in enumerate(orders[s]):
                if len(book) == 10:
                    break
                if k < 0 or k in book:
                    continue
                group, breakout, narrow = features[s,j]
                seg, o, _, _, _, price = bars[t,k]
                prev = bars[t-1,k]
                if not (seg == bars[s,k,0] == prev[0] and price > 0 and 0 < o <= 1.28*prev[2]):
                    continue
                if ((mode == 'break' and not breakout)
                        or (mode == 'vcp' and not (breakout and narrow))
                        or (mode == 'sector2' and group >= 0 and
                            sum(p['group']==group for p in book.values()) >= 2)):
                    skips += 1
                    continue
                risk = min(.12,max(.04,2*atr[s,k]))
                budget = min(slot, cash, nav*.005/risk if mode == 'risk05' else nav)
                if limit is not None:
                    ceiling = limit(s, k, book, risk)
                    if not 0 <= ceiling <= .1:
                        raise ValueError('position limit')
                    if not ceiling:
                        skips += 1
                        continue
                    budget = min(budget, nav*ceiling)
                unit = price*(1+slip)*(1+fee)
                qty = int(budget/unit)
                if qty:
                    cash -= qty*unit
                    book[k] = dict(group=group, age=0, seg=seg, o=o, stop=1-risk, qty=qty,
                                   unit=price, cost=qty*unit, mark=1., frozen=False,
                                   pending=False, half=False, received=0.)
        exposure += 1-cash/nav
        mtm = 0.
        for k,p in list(book.items()):
            p['age'] += 1
            seg, o, c, h, l, _ = bars[t,k]
            p['frozen'] |= seg != p['seg']
            exit_price = None
            if p['frozen']:
                if p['age'] >= 20 or t == end:
                    exit_price = p['mark']*(1-cut)*(1-fee-tax[t]-slip)
            else:
                o,c,h,l = (v/p['o'] for v in (o,c,h,l))
                locked = h == l and h < .72*p['mark'] and t != end
                net = (1-slip)*(1-fee-tax[t])
                if not locked:
                    if p['pending']:
                        exit_price = o*net
                    elif o >= 1.15-1e-10:
                        exit_price = o*net
                    else:
                        if p['half'] and not p['received']:
                            n = p['qty']//2
                            p['qty'] -= n
                            p['received'] = n*p['unit']*o*net
                            cash += p['received']
                            halves += 1
                        if h >= 1.15-1e-10:
                            exit_price = 1.15*net
                        elif p['age'] >= 20 or t == end:
                            exit_price = c*net
                if mode == 'partial' and p['age']==5 and c>1 and p['qty']>=2:
                    p['half'] = True
                if p['half']:
                    p['stop'] = max(1.,bars[t-9:t+1,k,2].mean()/p['o'])
                if c <= p['stop']+1e-10:
                    p['pending'] = True
                p['mark'] = c
            if exit_price is not None:
                sale = p['qty']*p['unit']*exit_price
                cash += sale
                trades.append((p['received']+sale)/p['cost']-1)
                del book[k]
            else:
                mtm += p['qty']*p['unit']*p['mark']
        nav = cash+mtm
        if cash < -.01 or not np.isfinite(nav) or nav<=0:
            raise ValueError('balance')
        peak = max(nav,peak)
        dd = min(dd,nav/peak-1)
        curve.append(nav)
    if book:
        raise ValueError('unsettled')
    return [(nav/1e8)**power-1,nav/1e8-1,dd,len(trades),exposure/len(curve),skips,halves],curve


def run():
    from entry_study import Study, BASE, training_input, span
    from risk_study import emit,HASH
    data = training_input()
    bars, dates, orders, atr, cap = data
    study = Study(*data)
    study.check('full')
    _,ptr,meta = json.loads(Path('days.json').read_text())
    idx = {d[0]:j for j,d in enumerate(meta)}
    rows = np.load('rows.npy',mmap_mode='r')
    features = np.full((*orders.shape,3),-1,dtype='int32')
    with np.load('followup.npz') as side:
        for t,d in enumerate(dates):
            if d < '20190101':
                continue
            j = idx[d]
            ids = {int(k):q for q,k in enumerate(rows[ptr[j]:ptr[j+1],0])}
            features[t] = side[d][[ids[k] for k in orders[t]]]
    args = (bars,orders,atr,cap,study.ref.tax,features)
    for tag,window in study.windows.items():
        _,ref,_ = study.run(BASE,tag)
        metrics,curve = account(*args,window,'B')
        np.testing.assert_allclose(ref,curve,rtol=1e-10,atol=.001)
        if tag=='full':
            np.testing.assert_allclose(metrics[2:4],[-.191608038,929],atol=1e-7)
    for tag,window in {**study.windows,'sector':span(dates,'20201201','20261211')}.items():
        for mode in ['B','break','vcp','sector2','risk05','partial']:
            for label,kw in [('base',{}),('cost',dict(slip=.0015)),('lost',dict(cut=1.)),('delay',dict(lag=2))]:
                result,_ = account(*args,window,mode,**kw)
                emit('study '+tag+' '+mode+' '+label,result)
    print('RS_COMPLETE',HASH.hexdigest())


def checks():
    x = np.array([[100+i,1,100] for i in range(70)],float)
    x[-6:-1,1:] /= 2
    assert contraction(x)
    x[-1,1:] = 1e6
    assert contraction(x)
    b = np.tile([1,100,100,101,99,100],(30,10,1)).astype(float)
    o = np.tile(np.arange(10),(30,1))
    a = np.full_like(o,.03,dtype=float)
    f = np.zeros((30,10,3),int)
    args = (b,o,a,np.arange(30)==10,np.zeros(30),f,(10,29,1.))
    assert account(*args,'sector2')[0][3]==2
    assert account(*args,'vcp')[0][3]==0
    b[15,:,2:4] = [106,107]
    b[16,:,1:4] = [102,103,104]
    assert account(*args,'partial')[0][-1]==10
    b[16,:,1:4] = [116,116,117]
    assert account(*args,'partial')[0][-1]==0


if __name__=='__main__':
    try:
        {'restore':restore,'run':run,'test':checks}[sys.argv[1]]()
    except Exception as e:
        print('FOLLOWUP_FAILED',type(e).__name__,[f.lineno for f in traceback.extract_tb(e.__traceback__)])
        sys.exit(1)
