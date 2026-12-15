"""Four research questions, five isolated cash ledgers. No order API or holdings access."""
import copy
import datetime as dt
from functools import partial
import hashlib
import json
import os
import re
import numpy as np

import b_web as b
import forward
import four_models

PREFIX = 'four1_'
VERSION = 'engistock.four.1'
NAMES = ('base', 'trim', 'mlp', 'lstm', 'edge')
GATE = .60
CAP = .05


def opening():
    return dict(forward.account(), wins=0, bought=0, gain=0., loss=0., realized=0.,
                entryDays=0, eligible=0, gross=0., net=0.)


def new():
    return dict(version=VERSION, capital=forward.START, days=0, missed=0, history=[],
                accounts={name:opening() for name in NAMES})


def choose(top, atr, out, allow):
    """Stable ATR split by raw ATR14/close. Neither the stop clip nor AI reranks B."""
    if (len(top)!=10 or len(set(top))!=10 or len(atr)!=10 or not np.isfinite(atr).all()
            or min(atr)<=0):
        raise ValueError('shortlist')
    high = set(np.argsort(atr, kind='stable')[-2:])
    hot = [s for i,s in enumerate(top) if i in high]
    low = [s for s in top if s not in hot]
    if not allow:
        return hot, {name:[] for name in NAMES}
    for name in ('mlp','lstm','upside','downside','ev'):
        v = out[name]
        if (len(v)!=10 or not np.isfinite(v).all() or (name!='ev' and min(v)<0)
                or (name in ('mlp','lstm') and max(v)>1)):
            raise ValueError('forecast')
    if not np.allclose(np.subtract(out['upside'], out['downside']),out['ev'],atol=1e-10,rtol=0):
        raise ValueError('payoff')
    plans = dict(base=top, trim=top, edge=[top[j] for j in np.argsort(-np.array(out['ev']),kind='stable')[:5]])
    for k in ('mlp','lstm'):
        plans[k] = low if max(out[k])>=GATE else []
    return hot, plans


def lock(sig, out, atr, clock, reference=None):
    day, entry = sig['date'], sig['entry']
    if (entry!=b.next_open(day) or b.posting.target(clock)!=day or
            sig['allow']!=(2*sig['above']>=sig['total']) or not out['cutoff'][:4]<day[:4]):
        raise ValueError('comparison date')
    stamp = clock.astimezone(b.collect.KST).strftime('%Y%m%d%H%M%S')
    timely = sig['timely'] and day+'153000'<=sig['stamp']<=stamp<entry+'090000'
    items = copy.deepcopy(sig['primary'])
    codes = [s['code'] for s in items]
    hot, plans = choose(codes, atr, out, sig['allow'])
    if reference:
        for k,ref in [('base','B'),('mlp','mlp'),('lstm','lstm'),('edge','lstmEV')]:
            if plans[k]!=reference['signals'][ref]:
                raise ValueError('reference selection mismatch')
        print('FOUR_REFERENCE_OK', day, flush=True)
    for i,s in enumerate(items):
        stop = max(.04,min(.12,2*atr[i]))
        if s['rank']!=i+1 or abs(stop-s['stop'])>5.01e-8:
            raise ValueError('stop parity')
        s['stop'] = stop
    if not timely:
        plans = {name:[] for name in NAMES}
    return dict(date=day, entry=entry, stamp=stamp, sourceStamp=sig['stamp'],
                timely=timely, allow=sig['allow'], primary=items, high=hot, atr=atr,
                plans=plans, threshold=GATE, cap=CAP, cutoff=out['cutoff'], model=out['model'],
                forecast={k:out[k] for k in ('mlp','lstm','ev','upside','downside')}
                         if timely and sig['allow'] else {})


def settle(book, day, px):
    """Only the exact, pre-open decision can buy. Existing exits survive a missed run."""
    prior = book.pop('next',None)
    if prior and prior['entry']!=day:
        raise ValueError('unmatched session')
    valid = bool(prior and prior['timely'])
    book['days'] += 1
    book['missed'] += int(not valid)
    active = valid and prior['allow']
    by_code = {v['code']:v for v in prior['primary']} if valid else {}
    row = dict(date=day, kind='missed' if not valid else 'open' if active else 'wait',
               source=prior['date'] if prior else None, stamp=prior.get('confirmed',prior['stamp']) if prior else None,
               accounts={})
    for name in NAMES:
        acc = book['accounts'][name]
        plans = prior['plans'][name] if active else []
        picks = [by_code[c] for c in plans]
        caps = {c:CAP for c in prior['high']} if name=='trim' and active else None
        audit = dict(buy=[],sell=[],skip=[])
        decision = dict(timely=valid, allow=active, primary=picks)
        forward.step(acc,day,px,decision,False,caps=caps,audit=audit)
        acc['bought'] += len(audit['buy'])
        acc['entryDays'] += int(bool(audit['buy']))
        acc['eligible'] += int(bool(plans))
        acc['gross'] += audit['exposure']
        for s in audit['sell']:
            gain = s['net']>0
            acc['wins'] += int(gain)
            acc['gain' if gain else 'loss'] += s['net']
            acc['realized'] += s['pnl']
            acc['net'] += s['net']
        if acc['bought']!=acc['exits']+len(acc['lots']):
            raise ValueError('fill reconciliation')
        row['accounts'][name] = dict(audit, nav=round(acc['nav']), plans=plans,
                                     held=len(acc['lots']), cash=round(acc['cash']))
    book['history'].append(row)
    del book['history'][:-90]


def summary(book):
    """Keep detailed recent fills and a longer chart inside the fixed encrypted frame."""
    result = {k:book[k] for k in ('version','capital','start','days','missed','accounts','next')}
    # The encrypted private journals keep the complete execution audit.
    result['history'] = []
    for i,row in enumerate(book['history']):
        accounts = row['accounts']
        if i < len(book['history'])-15:
            accounts = {k:dict(nav=v['nav']) for k,v in accounts.items()}
        result['history'].append(dict(row,accounts=accounts))
    return result


def source(sig):
    return hashlib.sha256(b.encode(sig)).hexdigest()


def receipt(store, book):
    """Use the server's completion time as well as the model's decision time.

    Never edit a sealed file. Reapply the same gate on read before settlement,
    including when a process was interrupted immediately after upload.
    """
    n = book['next']
    label = PREFIX+n['date']
    assets = [name for name in store.assets if name.startswith(label+'-')]
    if len(assets)!=1:
        raise ValueError('ambiguous receipt')
    name = assets[0]
    meta = store.request('/releases/assets/'+str(store.assets[name]))
    if meta['name']!=name or meta['state']!='uploaded':
        raise ValueError('incomplete receipt')
    updated = dt.datetime.fromisoformat(meta['updated_at'])
    if updated.tzinfo is None:
        raise ValueError('ambiguous time')
    confirmed = updated.astimezone(b.collect.KST).strftime('%Y%m%d%H%M%S')
    if confirmed<n['date']+'153000':
        raise ValueError('receipt predates close')
    n['confirmed'] = confirmed
    if confirmed>=n['entry']+'090000':
        n.update(timely=False,plans={k:[] for k in NAMES},forecast={})
    return confirmed


def update(store, key, sig):
    day = sig['date']
    stamps = sorted(m[1] for name in store.assets
                    if (m:=re.fullmatch(PREFIX+r'(\d{8})-\d+-[a-f0-9]{64}\.es1',name)))
    if len(stamps)!=len(set(stamps)) or (stamps and stamps[-1]>day):
        raise ValueError('journal conflict')
    book = new()
    if stamps:
        last = stamps[-1]
        book = json.loads(store.read(PREFIX+last,key)['book.json'])
        if (book['version']!=VERSION or book['next']['date']!=last or set(book['accounts'])!=set(NAMES)
                or book['capital']!=forward.START or book['next']['threshold']!=GATE or book['next']['cap']!=CAP):
            raise ValueError('journal schema')
        receipt(store,book)
        if last==day:
            if book['source']!=source(sig):
                raise ValueError('source changed')
            print('FOUR_PRESERVED',day,book['next']['entry'],book['next']['stamp'],flush=True)
            return summary(book)
    due = b.posting.sessions_after(stamps[-1],day) if stamps else []
    frames, sources, names = b.latest_frames(store,key,max(61,len(due)),reader=partial(b.data.frame,bars=True))
    if due and [f[0] for f,_ in frames[-len(due):]]!=due:
        raise ValueError('price gap')
    for f,_ in frames[len(frames)-len(due):]:
        settle(book,f[0],f[1])
    forecasts, atr = four_models.forecast(store,key,sig,frames,sources,names)
    ref = store.read('shadowlab1_'+day,key)
    locked = lock(sig,forecasts,atr,b.collect.today(),json.loads(ref['shadow.json']) if ref else None)
    book.update(next=locked, source=source(sig), revision=os.environ.get('GITHUB_SHA'),
                run=os.environ.get('GITHUB_RUN_ID'))
    book.setdefault('start',locked['entry'])
    if len(store.assets)>=990:
        raise ValueError('capacity')
    data = {'book.json':b.encode(book)}
    store.write(PREFIX+day,key,data)
    if store.read(PREFIX+day,key)!=data:
        raise ValueError('readback')
    confirmed = receipt(store,book)
    print('FOUR_READY',day,locked['entry'],confirmed,'on-time' if locked['timely'] else 'late',flush=True)
    return summary(book)
