"""Private, read-only verification on 100 future decisions and 20 settling sessions.

The first comparison receipt (Dec 15 close) is already seen. It is useful for
a schema and receipt test only and is never included in the prospective sample.
No retroactive fitting, orders, journal writes, or public performance logging.
"""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import b_tracking
import b_web as b
import collect
import four
import forward
import posting
from swing_sim import tax
from ..data import HOLD
from ..rebuild.book import TESTS, replay
from ..rebuild.forward_check import saved, validated
from ..rebuild.settlement import reconcile
from .rules import decide, policies

START = '20261216'
DEMO = '20261215'
COUNT = 100
HASHES = {
    'rules.py':'f90ae5c63d6f618582ee91176a3514c1c8b151f606e20d67f1329b15928f93c9',
    '../rebuild/book.py':'d3d5046e6ee13c1efa10992e5855ac7994bc538ffa74e1a799ca65d53e734dfd',
    '../account.py':'fb586e73afd73f511932c80349f653544cd441356dd51851e9e35bde48f51e44',
    '../../four.py':'cd6e3553996548c7b9810c90106baa7372c7bab7c6accf4698012340017f2491'
}


def dates():
    root = Path(__file__).parent
    for name, digest in HASHES.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('research definition changed')
    out = [START]
    for _ in range(COUNT+HOLD-1):
        out.append(b.next_open(out[-1]))
    return out


def stamp(value):
    return value.astimezone(collect.KST).strftime('%Y%m%d%H%M%S')


def receipt(store, key, day, origin, now):
    """Link the preserved B selection, source receipt and the AI predictions."""
    signal = saved(store, key, day, origin, now)
    if signal is None:
        return None
    books = []
    for prefix in (forward.PREFIX, four.PREFIX):
        tag = prefix+day
        names = [n for n in store.assets if n.startswith(tag+'-')]
        if not names:
            return None
        if len(names)!=1 or not re.fullmatch(tag+r'-\d+-[a-f0-9]{64}\.es1', names[0]):
            raise ValueError('ambiguous pre-open journal')
        books.append(json.loads(store.read(tag,key)['book.json']))
    source, book = books
    sig, locked = source['next'], book['next']
    if (book['version']!=four.VERSION or source['version']!=forward.VERSION
            or book['source']!=four.source(sig) or locked['threshold']!=.60 or locked['cap']!=.05):
        raise ValueError('journal identity')
    for field in ('date','entry','allow'):
        if sig[field]!=signal[field] or locked[field]!=signal[field]:
            raise ValueError('disagreeing journals')
    confirmed = four.receipt(store,book)
    if not (locked['timely'] and sig['timely'] and day+'153000'<=sig['stamp']==
            locked['sourceStamp']<=locked['stamp']<signal['entry']+'090000'
            and locked['stamp']<=confirmed<=stamp(now)):
        return None
    if (not re.fullmatch(r'[a-f0-9]{64}',locked['model'])
            or not re.fullmatch(r'\d{8}',locked['cutoff']) or locked['cutoff'][:4]>=day[:4]):
        raise ValueError('model lineage')
    if not (sig['above']==signal['above'] and sig['total']==signal['total']):
        raise ValueError('market totals')
    base = [b_tracking.identity(s) for s in signal['stocks']]
    for pack in (sig,locked):
        if [b_tracking.identity(s) for s in pack['primary']]!=base:
            raise ValueError('B ranks')
    codes = [s['code'] for s in signal['stocks']]
    high, plans = four.choose(codes,locked['atr'],locked['forecast'],signal['allow'])
    if high!=locked['high'] or plans!=locked['plans'] or (not signal['allow'] and locked['forecast']):
        raise ValueError('candidate changes')
    return signal,locked


def build(frames, records):
    calendar = dates()
    if ([f[0] for f in frames]!=calendar or len(records)!=COUNT or
            any(row is None for row in records)):
        raise ValueError('incomplete forward window')
    series, seen = [None]*len(calendar), {}
    ticks, symbols, x = [],[],[]
    years = {}
    for t, (sign,locked) in enumerate(records):
        if (locked['date']!=calendar[t] or locked['entry']!=calendar[t+1] or
                not sign['timely'] or not locked['timely'] or locked['allow']!=sign['allow']):
            raise ValueError('unconfirmed session')
        annual = (locked['model'], locked['cutoff'])
        if years.setdefault(calendar[t][:4],annual)!=annual:
            raise ValueError('annual model changed')
        rows = validated(frames[t],sign)
        if not rows:
            continue
        ids = []
        for j,(k,f) in enumerate(rows):
            s = locked['primary'][j]
            if (b_tracking.identity(s)!=k or s['rank']!=j+1 or
                    f[32]!=locked['atr'][j] or abs(s['stop']-np.clip(2*f[32],.04,.12))>1.e-8):
                raise ValueError('terms revised')
            ids.append(len(ticks))
            ticks.append(t)
            symbols.append(seen.setdefault(k,len(seen)))
            x.append(f)
        series[t] = decide(ids, locked['atr'], locked['forecast'])
    tape = np.zeros((1+len(seen)*len(calendar),7))
    lut = np.zeros((len(calendar),len(seen)),int)
    for t, frame in enumerate(frames):
        for k, i in seen.items():
            p = frame[1].get(k)
            if p:
                r = 1+t*len(seen)+i
                tape[r,:6] = p[:6]
                if not np.isfinite(tape[r,:6]).all() or min(tape[r,:6])<=0:
                    raise ValueError('invalid quote')
                lut[t,i] = r
    feats = np.array(x).reshape(-1,50)
    db = SimpleNamespace(dates=calendar,days=len(calendar),tape=tape,lut=lut,
              t=np.array(ticks,int),sid=np.array(symbols,int),x=feats,
              tax=np.array([tax(d) for d in calendar]),stops=np.clip(2*feats[:,32],.04,.12))
    return db, policies(series)


def evaluate(frames, records):
    db, specs = build(frames,records)
    result = {}
    for k in ['B','trim','both8','equalB','joint','jointB','boost']:
        s = specs[k]
        stats = {'signals':sum(bool(row) for row in s.orders)}
        for test in ('std','strict'):
            r = replay(db,s,(0,db.days-1),TESTS[test])
            reconcile(db,r,TESTS[test])
            m = r.metrics()
            if any(u.day>COUNT or u.reason=='end' for u in r.trades):
                raise ValueError('incomplete exit')
            stats[test] = {field:m[field] if np.isfinite(m[field]) else None
                           for field in ('n','win','avg','total','dd','gain','loss','exposure','break')}
            stats[test]['entryDays'] = len({tr.day for tr in r.trades})
        result[k] = stats
    return result


def digest(part, done, lineage):
    return hashlib.sha256(b.encode([done[part],lineage[part]])).hexdigest()


def read_private(store, key, now):
    """Do not interpret missing or late decisions as voluntary cash allocations."""
    calendar = dates()
    state = dict(first=calendar[0], last=calendar[COUNT-1], after=calendar[-1],
                 due=0, valid=0, status='PENDING')
    target = posting.target(now)
    if target<START:
        return state,None
    _,_,plan,done,lineage = b.fs.partitions(store,b.panel.baseline())
    if len(plan)!=len(done):
        raise ValueError('feature gap')
    prefix = b.fs.PREFIX
    stamps = [x[len(prefix):] for x in plan if len(x)==len(prefix)+8 and x>=prefix+START]
    if stamps[:len(calendar)]!=calendar[:len(stamps)] or (stamps and stamps[-1]>target):
        raise ValueError('trading calendar')
    due = [d for d in calendar[:COUNT] if b.next_open(d)+'090000'<=stamp(now)]
    state['due'] = len(due)
    if len(stamps)<len(due):
        state['status'] = 'MISSING_DATA'
        return state,None
    records = [receipt(store,key,d,digest(prefix+d,done,lineage),now) for d in due]
    state['valid'] = sum(x is not None for x in records)
    if state['valid']!=state['due']:
        state['status'] = 'INCOMPLETE'
        return state,None
    if len(stamps)<len(calendar) or target<calendar[-1] or len(records)!=COUNT:
        return state,None
    rows,_,_ = b.latest_frames(store,key,len(stamps))
    outcome = evaluate([f for f,_ in rows[:len(calendar)]],records)
    state['status'] = 'QUALITY_REVIEW'
    return state,outcome


def check_fixture(store, key, now):
    """Real certificate format check only. Not an extra observation."""
    _,_,_,done,lineage = b.fs.partitions(store,b.panel.baseline())
    demo = receipt(store,key,DEMO,digest(b.fs.PREFIX+DEMO,done,lineage),now)
    if demo is None:
        raise ValueError('missing original example')
    print('JOINT_RECEIPT_OK',DEMO,demo[1]['entry'],demo[1]['confirmed'],flush=True)
