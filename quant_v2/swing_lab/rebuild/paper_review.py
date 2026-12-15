"""Read-only horizon evaluator for a separately sealed B / HP cohort."""
import datetime as dt
import hashlib
import json
import math
import os
import re
from types import SimpleNamespace
import numpy as np

import b_web as b
import collect
import posting
from swing_sim import tax
from ..data import HOLD,O,C,RAW
from ..frozen_review import horizon
from ..prospect import origin
from .book import TESTS,Strategy,replay
from .regimes import policy
from .paper import verify_files,validate,receipt,digest,instruction,PREFIX
from .settlement import reconcile


def reconstruct(record,previous,frames):
    validate(record)
    day=record['origin']['date']
    days=horizon(day)
    if (not frames or len(frames)>len(days) or [v[0] for v in frames]!=days[:len(frames)]
            or b.next_open(previous[0])!=day):
        raise ValueError('trading days')
    _,prices,keys,x,_=frames[0]
    breadth=(x[:,[20,21]]>0).mean(0).tolist()
    prior=float((previous[3][:,20]>0).mean())
    if digest(x)!=record['featureHash'] or breadth!=record['breadth'] or prior!=record['prior']:
        raise ValueError('point in time observations')
    code_to_index={k[1].decode('ascii'):i for i,k in enumerate(keys)}
    if len(keys)!=len(code_to_index):
        raise ValueError('duplicates')
    codes=sorted(record['terms'])
    pos=[code_to_index[c] for c in codes]
    for c,i in zip(codes,pos,strict=True):
        p=np.asarray(prices[keys[i]],float)
        line=instruction(np.clip(2*x[i,32],.04,.12),math.expm1(x[i,44]),p[C]*p[RAW]/p[O])
        if line!=record['terms'][c]:
            raise ValueError('size changed')
    if len(days)!=len(frames):
        return None
    n=len(pos)
    size=len(days)
    quotes=np.zeros((1+size*n,7))
    lut=np.zeros((size,n),int)
    for t,(_,price_map,*_) in enumerate(frames):
        for j,i in enumerate(pos):
            bar=price_map.get(keys[i])
            if bar:
                idx=1+t*n+j
                quotes[idx,:6]=bar[:6]
                if not np.isfinite(quotes[idx,:6]).all() or min(quotes[idx,:6])<=0:
                    raise ValueError('price')
                lut[t,j]=idx
    stops=np.array([record['terms'][c]['stop'] for c in codes])
    db=SimpleNamespace(dates=days,t=np.zeros(n,int),sid=np.arange(n),tape=quotes,lut=lut,
                       x=x[pos],stops=stops,tax=np.array([tax(d) for d in days]))
    results={}
    for name,plan in record['signals'].items():
        weak=name=='HP' and record['state']=='weak'
        orders=[[codes.index(c) for c in plan]]+[[] for _ in range(HOLD)]
        recipe=Strategy(orders,policy=policy(clock=10) if weak else None)
        results[name]={}
        for mode in ['std','strict']:
            acc=replay(db,recipe,(0,HOLD),TESTS[mode])
            if any(tr.day!=1 or tr.reason=='end' for tr in acc.trades):
                raise ValueError('unfinished')
            if mode=='strict' and any(tr.qty!=record['terms'][codes[tr.ix]]['qty'] for tr in acc.trades):
                raise ValueError('quantity changed')
            reconcile(db,acc,TESTS[mode],np.array([weak]))
            metrics=acc.metrics()
            results[name][mode]={k:metrics[k] if np.isfinite(metrics[k]) else None
                             for k in ('n','total','dd','win','avg','stop','target','time','break')}
    return results


def read_private(store,key,now,day):
    verify_files()
    raw=store.read(PREFIX+day,key)
    record=json.loads(raw['hp.json'])
    stamp=dt.datetime.fromisoformat(record['generated'])
    server=dt.datetime.fromisoformat(receipt(store,record))
    if max(stamp,server)>now or record['origin']!=origin(store,key,day,stamp):
        raise ValueError('date or baseline')
    _,_,parts,done,lineage=b.fs.partitions(store,b.panel.baseline())
    keypart=b.fs.PREFIX+day
    if len(parts)!=len(done) or keypart not in done:
        raise ValueError('features pending')
    source=hashlib.sha256(b.encode([done[keypart],lineage[keypart]])).hexdigest()
    if record['origin']['source']!=source:
        raise ValueError('source')
    dates=[k[len(b.fs.PREFIX):] for k in parts if len(k)==len(b.fs.PREFIX)+8 and k>=keypart]
    if not dates or dates[-1]>posting.target(now):
        raise ValueError('unverified')
    rows,_,_=b.latest_frames(store,key,len(dates)+1)
    previous=rows[0][0]
    frames=[f for f,_ in rows[1:HOLD+2]]
    results=reconstruct(record,previous,frames)
    return results,len(frames)-1,server


def review():
    store=b.Draft()
    dates=sorted(m[1] for k in store.assets
                 if (m:=re.fullmatch(PREFIX+r'(\d{8})-\d+-[a-f0-9]{64}\.es1',k)))
    if not dates:
        raise ValueError('no forward seal')
    day=dates[-1]
    results,n,stamp=read_private(store,os.environ['KRX_TOKEN'].strip(),collect.today(),day)
    dates=horizon(day)
    print('REBUILD_READBACK',day,dates[1],dates[-1],n,stamp.isoformat(timespec='seconds'),
          'MATURE' if results is not None else 'PENDING',flush=True)
    # An independent screen of existing B snapshots. Never called by a daily job.
    from .forward_check import report
    report(store,os.environ['KRX_TOKEN'].strip(),collect.today())
    # Schema-only check on an already observed example. No new decisions.
    from ..joint.forward_eval import check_fixture
    from four_review import Reader
    check_fixture(Reader(store),os.environ['KRX_TOKEN'].strip(),collect.today())
