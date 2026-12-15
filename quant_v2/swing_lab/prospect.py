"""Manual forward-only shadow record, separate from dashboard and trading.

Run only after the matching encrypted B record has been produced. A missing,
late, changed or contradictory session fails closed. No order API is used.
Only the date, run status and timestamp may appear in the public receipt.
"""
from contextlib import redirect_stdout
from functools import partial
import hashlib
import io
import json
import os
import sys
import numpy as np
import b_web as b
import b_tracking
import collect
import posting
from .data import END,folder,save_panel
from .vintage import DECAY
from .stages import low_atr
from .shortlist import make_tables,train_years
from .universe import train_universe
from .network import SEEDS,expected

VERSION = 'engistock.shadow.1'
PREFIX = 'shadowlab1_'
NAMES = ('B','B13','B10','Bhalf15','Bhalf13','Bhalf10','B5','safe','recent5',
         'recent5cap','recent6','breadth','both','mlp','cnn','lstm','gru',
         'lstm5','lstm60','gru5','gru60','lstmEV')


def clockcheck(day,entry,now):
    stamp = now.astimezone(collect.KST).strftime('%Y%m%d%H%M')
    if not (END<day<'20270101' and posting.target(now)==day and b.next_open(day)==entry and
            day+'1530'<=stamp<entry+'0900'):
        raise ValueError('outside the forward window')


def origin(store,key,day,now):
    entry = b.next_open(day)
    clockcheck(day,entry,now)
    pack = store.read(b_tracking.PREFIX+day,key)
    doc = json.loads(pack['track.json'])
    last = doc['days'][-1]
    if (doc['version']!=b_tracking.VERSION or last['entry']!=entry or last['date']!=day
            or not last['timely'] or len(last['stocks'])!=10):
        raise ValueError('missing pre-open source')
    return dict(date=day,entry=entry,source=doc['source'],allow=last['allow'],
                generated=doc['generated'],top=[s['code'] for s in last['stocks']])


def prepare(store,key,now):
    day = posting.target(now)
    anchor = origin(store,key,day,now)
    root = folder()
    def records():
        stream = b.rank_ic.stream(store,key,reader=partial(b.data.frame,bars=True))
        for frame,names in stream:
            if frame[0]==day:
                keys = [v.decode('ascii') for _,v in frame[2]]
                if len(set(keys))!=len(keys):
                    raise ValueError('ambiguous issue')
                (root/'anchor.json').write_bytes(b.encode(dict(anchor=anchor,keys=keys)))
            yield frame,names
    save_panel(records(),root,end=day)


def tickets(top,safe,recent5,recent6,spread,p,stock,ev):
    """Positions stay in B order after the ATR screen. ML lists are reranked."""
    orders = {k:[] for k in NAMES}
    if not top:
        return orders
    for k in ('B','B13','B10','Bhalf15','Bhalf13','Bhalf10'):
        orders[k] = top
    orders.update(B5=top[:5],safe=safe,recent5=recent5,recent5cap=recent5,recent6=recent6)
    if spread:
        orders['breadth'] = safe
    for k in ('mlp','cnn','lstm','gru'):
        if max(p[k])>=.60:
            orders[k] = safe
            if k=='mlp' and spread:
                orders['both'] = safe
    for k in ('lstm','gru'):
        ranks = np.argsort(-np.asarray(stock[k]),kind='stable')
        orders[k+'5'] = [top[i] for i in ranks[:5]]
        orders[k+'60'] = [top[i] for i in ranks if stock[k][i]>=.60]
    orders['lstmEV'] = [top[i] for i in np.argsort(-np.asarray(ev),kind='stable')[:5]]
    return orders


def predict(db):
    day = db.dates[-1]
    root = db.root
    obj = json.loads((root/'anchor.json').read_bytes())
    anchor,keys = obj['anchor'],obj['keys']
    clockcheck(day,anchor['entry'],collect.today())
    if day!=anchor['date'] or db.ptr[-1]-db.ptr[-2]!=len(keys):
        raise ValueError('identity')
    db.train_b(first=2016,decay=DECAY)
    enabled = np.arange(db.days)==db.days-1
    raw = db.top(db.base,allowed=enabled)[-1]
    def code(j):
        if not db.ptr[-2]<=j<db.ptr[-1]:
            raise ValueError('bad index')
        return keys[j-db.ptr[-2]]
    if [code(j) for j in raw]!=anchor['top'] or bool(db.allowed[-1])!=anchor['allow']:
        raise ValueError('does not reproduce existing B')
    top = db.top(db.base)
    safe = low_atr(db,top)[-1]
    recent5 = db.top(db.windows['H2.5'],n=5)[-1]
    smooth = sum(db.windows[k] for k in DECAY)/len(DECAY)
    recent6 = db.top(smooth,n=6)[-1]
    spread = bool(db.breadth[-1,0]-db.breadth[-1,1]>=.20)
    market,subset,ev = {},{},[]
    # No scores can override a frozen B wait day.
    if top[-1]:
        table,_ = make_tables(db,top)
        assert np.array_equal(table.indices[-10:],raw) and not np.isfinite(table.y[-10:]).any()
        with redirect_stdout(io.StringIO()):
            for k in ('mlp','cnn','lstm','gru'):
                p,_,_ = train_universe(db,table,k,None,'market',first=2026)
                market[k] = p[-10:].tolist()
            preds,_,_ = train_years(db,table,('lstm','gru'),start=2026)
        subset = {k:v[-10:,0].tolist() for k,v in preds.items()}
        ev = expected(preds['lstm'][-10:])[0].tolist()
    plans = tickets(top[-1],safe,recent5,recent6,spread,market,subset,ev)
    ids = set(raw)|set(recent5)|set(recent6)
    features = hashlib.sha256(np.ascontiguousarray(db.x[db.sl(db.days-1)]).tobytes()).hexdigest()
    record = dict(version=VERSION,origin=anchor,commit=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'],
                  featureHash=features,seeds=SEEDS,breadth=db.breadth[-1].tolist(),spread=spread,
                  stops={code(j):float(db.stops[j]) for j in sorted(ids)},
                  market=market,subset=subset,ev=ev,signals={k:[code(j) for j in js]for k,js in plans.items()})
    (root/'candidate.json').write_bytes(b.encode(record))
    print('SHADOW_PREPARED',day,anchor['entry'],flush=True)


def persist(store,key,record,now):
    anchor = record['origin']
    day = anchor['date']
    if anchor!=origin(store,key,day,now) or record['version']!=VERSION:
        raise ValueError('source advanced')
    if set(record['signals'])!=set(NAMES) or any(len(row)>10 or len(set(row))!=len(row)
                                                for row in record['signals'].values()):
        raise ValueError('schema mismatch')
    if not anchor['allow'] and any(record['signals'].values()):
        raise ValueError('wait day')
    if anchor['allow'] and record['signals']['B']!=anchor['top']:
        raise ValueError('B conflict')
    label = PREFIX+day
    if sum(name.startswith(label+'-') for name in store.assets)>1:
        raise ValueError('ambiguous checkpoint')
    existing = store.read(label,key)
    if existing:
        old = json.loads(existing['shadow.json'])
        if (old['origin']!=anchor or old['version']!=VERSION or
                old['featureHash']!=record['featureHash'] or old['signals']!=record['signals']):
            raise ValueError('locked record differs')
        return 'PRESERVED',old['generated']
    if len(store.assets)>=990:
        raise ValueError('capacity')
    mark = now.astimezone(collect.KST).isoformat(timespec='seconds')
    data = {'shadow.json':b.encode(dict(record,generated=mark))}
    store.write(label,key,data)
    if store.read(label,key)!=data:
        raise ValueError('readback failed')
    return 'SEALED',mark


def seal():
    original = json.loads((folder()/'candidate.json').read_bytes())
    if original['commit']!=os.environ['GITHUB_SHA'] or original['run']!=os.environ['GITHUB_RUN_ID']:
        raise ValueError('run mismatch')
    store = b.Draft()
    status,ts = persist(store,os.environ['KRX_TOKEN'].strip(),original,collect.today())
    print('SHADOW_'+status,original['origin']['date'],original['origin']['entry'],ts,flush=True)


if __name__=='__main__':
    try:
        from . import rebuild
        if rebuild.requested('prospect'):
            from .rebuild.paper import seal as extended
            extended()
        else:
            seal()
    except Exception as exc:
        print('SHADOW_FAILED',type(exc).__name__,flush=True)
        sys.exit(1)
