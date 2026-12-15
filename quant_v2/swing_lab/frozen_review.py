"""Independent read-only check of one sealed set of pre-open orders.

The original seal is checked without refitting. Its 22 single-date portfolios start in cash
and may open positions only at the first eligible open. Any unobserved part
of the 20-session horizon makes every outcome pending. Private return tables
are available to trusted local callers only. Never print tickers or scores.
"""
import datetime as dt
import hashlib
import json
import os
import re
import sys
import traceback
from types import SimpleNamespace
import numpy as np
import collect
import posting
import b_web as b
from swing_sim import tax
from .account import simulate
from .data import HOLD
from .stages import STAGES
from .prospect import VERSION, PREFIX, NAMES, SEEDS, tickets, origin, clockcheck

EXIT = dict(B13='all13', B10='all10', Bhalf15='half15',
            Bhalf13='half13', Bhalf10='half10')
SLOTS = dict(recent5=5, recent5cap=5, recent6=6)


def horizon(day):
    days = [day]
    for _ in range(HOLD):
        days.append(b.next_open(days[-1]))
    return days


def validate(record, frame):
    anchor = record['origin']
    day, prices, keys, x, _ = frame
    plans = record['signals']
    if day != anchor['date'] or record['version'] != VERSION or tuple(record['seeds']) != tuple(SEEDS):
        raise ValueError('version or day changed')
    if record['featureHash'] != hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest():
        raise ValueError('feature revision')
    by_code = {code.decode('ascii'): (i,(board,code)) for i,(board,code) in enumerate(keys)}
    if len(by_code) != len(keys) or not np.isfinite(x).all():
        raise ValueError('ambiguous security')
    top = anchor['top']
    if len(set(top)) != 10 or len(top) != 10:
        raise ValueError('source')
    enabled = anchor['allow']
    width = (x[:,[20,21]]>0).mean(0)
    if (not np.array_equal(width,record['breadth']) or enabled != (width[0]>=.5)
            or record['spread'] != (width[0]-width[1]>=.20)):
        raise ValueError('universe mismatch')
    if set(plans)!=set(NAMES) or any(len(set(v))!=len(v)for v in plans.values()):
        raise ValueError('signal schema')
    if enabled:
        if len(plans['recent5'])!=5 or len(plans['recent6'])!=6:
            raise ValueError('recent ranking')
        seen = set(top)|set(plans['recent5'])|set(plans['recent6'])
        safe = sorted(top,key=lambda code:x[by_code[code][0],32])[:8]
        inputs = [*record['market'].values(),*record['subset'].values(),record['ev']]
        if (set(record['market'])!={'mlp','cnn','lstm','gru'} or set(record['subset'])!={'lstm','gru'}
                or any(len(p)!=10 or not np.isfinite(p).all() for p in inputs)
                or not np.logical_and(np.asarray(inputs[:-1])>=0,np.asarray(inputs[:-1])<=1).all()):
            raise ValueError('model values')
        result = tickets(top,[code for code in top if code in safe],plans['recent5'],plans['recent6'],
                         record['spread'],record['market'],record['subset'],record['ev'])
    else:
        seen = set(top)
        result = {k:[] for k in NAMES}
    if result!=plans or set(record['stops'])!=seen:
        raise ValueError('ticket mismatch')
    for code in seen:
        j,key = by_code[code]
        if not prices.get(key) or record['stops'][code]!=np.clip(2*x[j,32],.04,.12):
            raise ValueError('stop or price')
    return {code:by_code[code][1] for code in sorted(seen)}


def run_once(record, frames):
    """Cohort, no capital recycling into any later signal, no year reset."""
    days = horizon(record['origin']['date'])
    if not frames or len(frames)>len(days) or [v[0] for v in frames] != days[:len(frames)]:
        raise ValueError('market data gap')
    keys = validate(record, frames[0])
    if len(frames)!=len(days):
        return None
    index = {code:i for i,code in enumerate(keys)}
    n = len(keys)
    size = len(days)
    bars = np.zeros((1+n*size,7),dtype=float)
    lut = np.zeros((size,n),dtype=int)
    for t,(_,prices,*_) in enumerate(frames):
        for j,key in enumerate(keys.values()):
            raw = prices.get(key)
            if raw:
                r = t*n+j+1
                bars[r,:6] = raw[:6]
                if not np.isfinite(bars[r,:6]).all() or min(bars[r,:6])<=0:
                    raise ValueError('invalid price')
                lut[t,j] = r
    db = SimpleNamespace(dates=days,t=np.zeros(n,dtype=int),sid=np.arange(n),tape=bars,lut=lut,
                         stops=np.array([record['stops'][c]for c in keys]),tax=np.array([tax(d)for d in days]))
    results = {}
    for k in NAMES:
        orders = [[index[c]for c in record['signals'][k]]]+[[]for _ in range(HOLD)]
        acc = simulate(db,orders,None,span=(0,HOLD),rule=STAGES[EXIT.get(k,'all15')],
                       slots=SLOTS.get(k,10),unit=.1 if k=='recent5cap' else None)
        if any(t.day!=1 or t.reason=='end' for t in acc.trades):
            raise ValueError('incorrect observation horizon')
        m = acc.metrics()
        # Keep the cash return, not the annualized extrapolation of a single event.
        results[k] = {f:m[f] if np.isfinite(m[f]) else None
                      for f in ['n','win','avg','total','dd','target','stop','time','break']}
    return results


def read_private(store, key, now, day):
    assets = [name for name in store.assets if name.startswith(PREFIX+day+'-')]
    if len(assets)!=1:
        raise ValueError('missing or duplicate seal')
    raw = store.read(PREFIX+day,key)
    rec = json.loads(raw['shadow.json'])
    stamp = dt.datetime.fromisoformat(rec['generated'])
    if stamp.tzinfo is None or stamp>now:
        raise ValueError('timestamp')
    anchor = origin(store,key,day,stamp)
    if rec['origin']!=anchor:
        raise ValueError('B checkpoint')
    frozen = dt.datetime.fromtimestamp(int(assets[0].split('-')[1])/1.e9,tz=collect.KST)
    clockcheck(day,anchor['entry'],frozen)
    if not -1. < (frozen-stamp).total_seconds() < 120.:
        raise ValueError('upload timestamp')
    _,_,plan,done,lineage = b.fs.partitions(store,b.panel.baseline())
    part = b.fs.PREFIX+day
    if len(done)!=len(plan) or part not in done:
        raise ValueError('pending features')
    if hashlib.sha256(b.encode([done[part],lineage[part]])).hexdigest()!=anchor['source']:
        raise ValueError('feature source')
    dates = [x[len(b.fs.PREFIX):]for x in plan if len(x)==len(b.fs.PREFIX)+8 and x>=part]
    if not dates or dates[-1]>posting.target(now):
        raise ValueError('unverified session')
    rows,_,_ = b.latest_frames(store,key,len(dates))
    frames = [v for v,_ in rows[:HOLD+1]]
    return run_once(rec,frames),len(frames)-1


def main():
    store = b.Draft()
    dates = sorted(m[1] for name in store.assets if
                   (m:=re.fullmatch(PREFIX+r'(\d{8})-\d+-[0-9a-f]{64}\.es1',name)))
    if not dates:
        raise ValueError('no dated seals')
    day = dates[-1]
    outcome,n = read_private(store,os.environ['KRX_TOKEN'].strip(),collect.today(),day)
    # Separately replay the new comparison from its encrypted annual cache.
    import four_review
    four_review.verify(store,os.environ['KRX_TOKEN'].strip())
    # Public metadata only. No selection, returns, holdings or private record.
    print('REVIEW_OK',day,horizon(day)[1],horizon(day)[-1],n,
          'MATURE' if outcome is not None else 'PENDING',flush=True)


if __name__=='__main__':
    try:
        from . import rebuild
        if rebuild.requested('review'):
            from .rebuild.paper_review import review as extended
            extended()
        else:
            main()
    except Exception as exc:
        print('REVIEW_FAILED',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
