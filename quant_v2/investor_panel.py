"""Prepare an ex-post comparison on frozen eligible lists. Only aggregates leave the runner."""
import csv
import json
import os
from pathlib import Path
import sys
import time
import traceback
from collections import deque

import numpy as np

import b_web
import factors
import investor_input as source
import rank_ic
import swing_data
from vault import Draft


def restore(store,key,frames):
    days=sorted(source.DATES)
    # A row for each exchange/security pair, including names which later disappear.
    ids={}
    order,quotes=[],[]
    base_gram=np.zeros((250,250))
    base_rhs=np.zeros(250)
    q=deque()
    trained=0
    for frame,_ in frames:
        d,px,keys,raw,_=frame
        if d>source.END:
            break
        if d<'20140101':
            continue
        if d>=source.START:
            if d!=days[len(quotes)]:
                raise ValueError('order')
            daily=[]
            for k,p in px.items():
                if p:
                    daily.append((ids.setdefault(k,len(ids)),int(p[0]),*p[1:]))
            quotes.append(np.asarray(daily,dtype=float))
            sid=np.array([ids[k] for k in keys],np.int32)
            if not np.all(raw[:,32]>0):
                raise ValueError('ATR')
            order.append([d,sid,raw[:,32].copy(),raw[:,44].copy(),raw[:,2].copy(),
                          b_web.design(raw)[:,:50].astype('float32'),(raw[:,[20,21]]>0).mean(0),
                          np.full(len(sid),np.nan),'99999999'])
        q.append(frame)
        if len(q)<21:
            continue
        start=q[0][0]
        if d<'20260101':
            mask,y=b_web.outcomes(q)
            if mask.sum()<100:
                raise ValueError('observed')
            if start<'20230101':
                x=b_web.design(q[0][3])[mask]
                x-=x.mean(0)
                base_gram+=x.T@x/len(x)
                base_rhs+=x.T@(y[mask]-y[mask].mean())/len(x)
                trained+=1
            else:
                old=order[-21]
                if old[0]!=start:
                    raise ValueError('label alignment')
                old[7][mask]=y[mask]
                old[8]=d
        q.popleft()
    if len(quotes)!=len(days) or trained<2000:
        raise ValueError('history')
    bars=np.full((len(days),len(ids),6),np.nan)
    for i,obs in enumerate(quotes):
        bars[i,obs[:,0].astype(int)]=obs[:,1:]
    codes=[k[1].decode() for k in ids]
    np.save('inv-bars.npy',bars)
    np.savez('inv-features.npz',codes=codes,dates=days,gram=base_gram,rhs=base_rhs,
             ptr=np.cumsum([0]+[len(r[1]) for r in order]),sid=np.concatenate([r[1] for r in order]),
             atr=np.concatenate([r[2] for r in order]),liquid=np.concatenate([r[3] for r in order]),
             ret20=np.concatenate([r[4] for r in order]),x=np.vstack([r[5] for r in order]),
             breadth=np.vstack([r[6] for r in order]),y=np.concatenate([r[7] for r in order]),
             end=[r[8] for r in order])
    print('I20_PANEL',len(days),trained,len(ids),flush=True)


def side(store,key):
    for _ in range(36):
        payload=store.read(source.LABEL,key)
        if payload:
            break
        print('I20_WAIT',flush=True)
        time.sleep(30)
        store=Draft()
    if not payload:
        raise ValueError('missing research input')
    meta=json.loads(payload['meta.json'])
    if (meta['start'],meta['end'],meta['fields'])!=(source.START,source.END,list(source.FIELDS)):
        raise ValueError('metadata')
    print('I20_SAMPLE',json.dumps(meta,separators=(',',':')),flush=True)
    Path('inv-flow.csv').write_bytes(payload['rows.csv'])


if __name__=='__main__':
    os.umask(0o077)
    try:
        key=os.environ['KRX_TOKEN'].strip()
        store=Draft()
        if sys.argv[1]=='panel':
            restore(store,key,rank_ic.stream(store,key,reader=swing_data.frame))
        elif sys.argv[1]=='flow':
            side(store,key)
        else:
            raise ValueError('mode')
    except Exception as err:
        print('I20_FAILED',type(err).__name__,[f.lineno for f in traceback.extract_tb(err.__traceback__)])
        sys.exit(1)
