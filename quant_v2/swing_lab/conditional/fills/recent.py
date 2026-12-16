"""Small locked panel for the one-time Namuh bar replay.

Read the already encrypted observations. No change to the owner's archive.
Only public issue codes, mixed across the two samples, enter the quote step.
No rankings, selections, returns, trading conditions or balances enter it.
"""
from functools import partial
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import traceback
import numpy as np
from ...data import O,C,H,L,SEG,RAW,VOL
from ..public_minutes import SNAPSHOT,tickers
from ..benchmarks import download
from .clocksample import URL
from .clock import LAST
from swing_sim import tax


def folder():
    return Path(os.environ['RUNNER_TEMP'])/'nh-regular-minute-check'


def prep():
    os.umask(0o077)
    dest=folder()
    dest.mkdir(mode=0o700)
    cap=dest/'cap.csv'
    cap.write_bytes(download(URL))
    if len(tickers(cap))!=80:raise ValueError('coverage')


def inputs():
    import b_web as b
    import b_tracking as tracker
    os.umask(0o077)
    root=folder()
    store=b.Draft()
    key=os.environ['KRX_TOKEN'].strip()
    obj=json.loads(store.read(tracker.PREFIX+LAST,key)['track.json'])
    history=tracker.public_days(obj['days'])
    if obj['version']!=tracker.VERSION or history[-1]['date']!=LAST:
        raise ValueError('frozen dates')
    sample=tickers(root/'cap.csv')
    # Read a few extra earlier/later observations to tolerate a recently
    # appended session without changing any of the frozen signals.
    frames,_,_=b.latest_frames(store,key,tracker.WINDOW+5,reader=partial(b.data.frame,bars=True))
    found={f[0]:f for f,_ in frames}
    symbols=sorted(set(sample)|{u['code'] for d in history for u in d['stocks']})
    assert len(symbols)<=tracker.WINDOW*10+len(sample)
    lookup={s:i for i,s in enumerate(symbols)}
    dates=[z['date'] for z in history]
    assert all(d in found for d in dates)
    n,m=len(history),len(symbols)
    daily=np.zeros((n,m,13),float)
    book=np.zeros((n,10),int)
    for t,row in enumerate(history):
        day,px,keys,x,_=found[row['date']]
        if t:assert row['date']==history[t-1]['entry']
        for (board,ticker),p in px.items():
            u=lookup.get(ticker.decode('ascii'))
            if u is not None and p:
                assert not daily[t,u,SEG]
                daily[t,u,:7]=int(p[0]),*p[1:6],p[9]*p[5]/p[1]
                daily[t,u,7:]=board,*p[5:10]
        pos={k:j for j,k in enumerate(keys)}
        for j,r in enumerate(row['stocks']):
            code=tracker.identity(r)
            u=lookup[r['code']]
            b32,b44=map(float,x[pos[code],[32,44]])
            assert daily[t,u,SEG] and daily[t,u,11]==r['close']
            assert abs(r['stop']-np.clip(2*b32,.04,.12))<1.e-7
            book[t,j]=u
            row['stocks'][j]=(b32,b44)
        assert len(set(book[t]))==10
    assert n==60 and dates[-1]==LAST
    meta=dict(days=dates,top=book,terms=np.array([r['stocks'] for r in history]),daily=daily,
              timely=[r['timely'] for r in history],allowed=[r['allow'] for r in history],
              public=[lookup[k] for k in sample])
    np.savez(root/'session.npz',**meta)
    # A single alphabetic set of public codes with no source indicator.
    (root/'universe.json').write_text(json.dumps(symbols))


def database(path):
    with np.load(path,allow_pickle=False) as a:
        dates=a['days'].tolist()
        q,order,terms=a['daily'],a['top'],a['terms']
        allowed,timely,public=a['allowed'].astype(bool),a['timely'].astype(bool),a['public']
    n,m=q.shape[:2]
    raw=q.reshape((-1,q.shape[-1]))
    tape=np.zeros((n*m+1,7))
    tape[1:]=raw[:,:7]
    lut=np.arange(1,n*m+1).reshape(n,m)
    lut[q[:,:,SEG]==0]=0
    exchange=np.zeros((n*m+1,2),int)
    exchange[1:,1]=raw[:,7].astype(int)
    x=np.zeros((n*m,50))
    top=[]
    for t in range(n):
        ix=t*m+order[t]
        x[ix,32]=terms[t,:,0]
        x[ix,44]=terms[t,:,1]
        top.append(ix.tolist())
    db=SimpleNamespace(tape=tape,lut=lut,n=n*m,t=np.repeat(np.arange(n),m),
        sid=np.tile(np.arange(m),n),days=n,dates=dates,exchange_data=exchange,
        x=x,stops=np.clip(2*x[:,32],.04,.12),tax=np.array([tax(d) for d in dates]),
        allowed=allowed,timely=timely,top=top,public=public,ohlcv=q[:,:,8:13].astype(int))
    return db


if __name__=='__main__':
    try:{'prepare':prep,'inputs':inputs}[sys.argv[1]]()
    except Exception as exc:
        print('NH_BARS_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
