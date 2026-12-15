"""One manually requested pre-open research decision, completely separate from B.

A sealed observation is never replaced. Authentication and encryption are
handled by the existing draft archive. Never emit a code, rank or decision.
"""
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import numpy as np

import b_web as b
import collect
from ..data import C,O,RAW,FEE,folder
from ..prospect import origin,clockcheck
from .book import TESTS
from .frozen import marks,portfolios,eligibility,confirm

VERSION='engistock.research.hp.1'
PREFIX='swingtrial1_'
FROZEN='11cb21cbdc5b0a58244212141f766b959475efee'
RULES='53089268c6686df19cf7a0c68863f439ca976c5e7a12d3981f5338c9b38140ca'


def verify_files():
    names=('frozen.py book.py common.py horizon_fit.py paths.py robustness.py '
           'switch.py transition.py ../data.py ../account.py ../../score10.py').split()
    path=Path(__file__).parent
    values=b''.join(hashlib.sha256((path/name).read_bytes()).digest() for name in names)
    if hashlib.sha256(values).hexdigest()!=RULES:
        raise ValueError('unfrozen implementation')


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def instruction(stop,adv,close):
    cap=TESTS['strict']
    limit=close*(1+cap.ceiling)
    budget=min(1.e7,adv*cap.participation)
    qty=math.floor(budget/(limit*(1+cap.costs.slip)*(1+FEE)))
    return dict(stop=float(stop),adv=float(adv),close=float(close),limit=float(limit),qty=qty)


def assemble(db,anchor,keys,st,ls,books):
    t=db.days-1
    x=db.x[db.sl(t)]
    if len(keys)!=len(x) or len(keys)!=len(set(keys)) or anchor['date']!=db.dates[t]:
        raise ValueError('panel alignment')
    def code(i):
        if not db.ptr[t]<=i<db.ptr[t+1]:
            raise ValueError('signal day')
        return keys[i-db.ptr[t]]
    baseline=[code(i) for i in ls['B'][t]]
    if anchor['top']!=baseline or anchor['allow']!=bool(db.allowed[t]):
        raise ValueError('independent baseline conflict')
    weak,broad=eligibility(st)
    state='weak' if weak[t] else 'strong' if broad[t] else 'wait'
    terms={}
    signals={}
    for k in ['B','HP']:
        row=books[k].orders[t]
        signals[k]=[code(j) for j in row]
        for i in row:
            q=db.tape[db.lut[t,db.sid[i]]]
            terms[code(i)]=instruction(db.stops[i],math.expm1(db.x[i,44]),q[C]*q[RAW]/q[O])
    return dict(version=VERSION,frozen=FROZEN,rules=RULES,origin=anchor,state=state,
                commit=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'],
                prior=float(st['fast'][t-1]),breadth=db.breadth[t].tolist(),
                signals=signals,terms=terms,featureHash=digest(x))


def validate(record):
    anchor=record['origin']
    if (record['version']!=VERSION or record['rules']!=RULES or record['frozen']!=FROZEN
            or not re.fullmatch('[a-f0-9]{40}',record['commit']) or not record['run'].isdecimal()
            or not re.fullmatch('[a-f0-9]{64}',record['featureHash'])):
        raise ValueError('identity')
    x,y=record['breadth']
    z=record['prior']
    if not all(0<=v<=1 for v in (x,y,z)) or anchor['allow']!=(x>=.5):
        raise ValueError('breadth')
    phase='weak' if y<.45 and x>z else 'strong' if x>=.5 and y>.65 else 'wait'
    plan=record['signals']
    if (set(plan)!={'B','HP'} or record['state']!=phase
            or plan['B']!=(anchor['top'] if anchor['allow'] else [])
            or len(anchor['top'])!=10 or len(set(anchor['top']))!=10
            or len(plan['HP'])!=(0 if phase=='wait' else 10)
            or len(set(plan['HP']))!=len(plan['HP'])
            or set(plan['B']+plan['HP'])!=set(record['terms'])):
        raise ValueError('signal mismatch')
    for code,item in record['terms'].items():
        if not re.fullmatch('[0-9A-Z]{6}',code) or not .04<=item['stop']<=.12:
            raise ValueError('term')
        if not 0<item['close'] or not 0<item['adv']:
            raise ValueError('size')
        if instruction(item['stop'],item['adv'],item['close'])!=item:
            raise ValueError('quantity')


def study(db):
    verify_files()
    info=json.loads((db.root/'anchor.json').read_bytes())
    anchor=info['anchor']
    clockcheck(anchor['date'],anchor['entry'],collect.today())
    scores=marks(db,full=False)
    st,ls,books=portfolios(db,scores,full=False)
    confirm(db,books)
    record=assemble(db,anchor,info['keys'],st,ls,books)
    validate(record)
    with os.fdopen(os.open(db.root/'hp.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:
        f.write(b.encode(record))
    print('REBUILD_READY',anchor['date'],anchor['entry'],flush=True)


def receipt(store,doc):
    """Require authentic server-side completion strictly before market open."""
    anchor=doc['origin']
    label=PREFIX+anchor['date']
    assets=[k for k in store.assets if k.startswith(label+'-')]
    if len(assets)!=1:
        raise ValueError('no unique seal')
    name=assets[0]
    meta=store.request('/releases/assets/'+str(store.assets[name]))
    if meta['state']!='uploaded' or meta['name']!=name:
        raise ValueError('upload')
    server=dt.datetime.fromisoformat(meta['updated_at'])
    local=dt.datetime.fromisoformat(doc['generated'])
    if server.tzinfo is None or local.tzinfo is None or (server-local).total_seconds() < -2:
        raise ValueError('time')
    for stamp in [local,server]:
        clockcheck(anchor['date'],anchor['entry'],stamp)
    return server.astimezone(collect.KST).isoformat(timespec='seconds')


def persist(store,key,record,now):
    validate(record)
    anchor=record['origin']
    day=anchor['date']
    if origin(store,key,day,now)!=anchor:
        raise ValueError('source changed')
    label=PREFIX+day
    matches=[x for x in store.assets if x.startswith(label+'-')]
    if matches:
        if len(matches)!=1:
            raise ValueError('duplicate seal')
        old=json.loads(store.read(label,key)['hp.json'])
        validate(old)
        if any(old[k]!=v for k,v in record.items() if k not in ('commit','run')):
            raise ValueError('locked record conflict')
        return 'PRESERVED',receipt(store,old)
    if len(store.assets)>=990 or store.read(label,key):
        raise ValueError('storage')
    payload=dict(record,generated=now.astimezone(collect.KST).isoformat(timespec='seconds'))
    packed={'hp.json':b.encode(payload)}
    store.write(label,key,packed)
    if store.read(label,key)!=packed:
        raise ValueError('readback')
    return 'SEALED',receipt(store,payload)


def seal():
    verify_files()
    doc=json.loads((folder()/'hp.json').read_bytes())
    if doc['commit']!=os.environ['GITHUB_SHA'] or doc['run']!=os.environ['GITHUB_RUN_ID']:
        raise ValueError('run changed')
    store=b.Draft()
    status,confirmed=persist(store,os.environ['KRX_TOKEN'].strip(),doc,collect.today())
    print('REBUILD_'+status,doc['origin']['date'],doc['origin']['entry'],confirmed,flush=True)
