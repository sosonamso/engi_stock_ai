"""Bounded cross-provider check on an ex-ante PUBLIC sample only.

Run before archive access in its own no-credential step. The membership is
pinned to a public April list. Never request the private candidate list.
Discard every minute file before leaving the process. No price is emitted.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import numpy as np
from .. import minute_audit as m
from .. import public_minutes as p
from ..benchmarks import download

LOCAL=Path('rs_clock.json')
URL='https://raw.githubusercontent.com/sosonamso/engi_stock_ai/'+p.SNAPSHOT+'/tickers_kr.csv'
SAMPLE='bc521c70fdcfc149697c7c1487ed05d614d76088c6b2c45f71a5f13ede11548a'


def summarize(candles,i):
    days=m.parse(candles)
    late={r['localDateTime'][:8]:r['currentPrice'] for r in json.loads(candles)
          if r['localDateTime'][8:]=='195900'}
    out={}
    for j,d in enumerate(days):
        if not len(d.at):continue
        obs=[int(d.o[0]) if d.at[0]==0 else None,int(d.h.max()),int(d.l.min()),
             int(d.close) if d.closed else None,int(d.volume)]
        row=dict(ohlcv=obs,complete=d.full,late=late.get(d.key))
        if j and d.initial and d.closed and days[j-1].closed:
            prem=days[j-1].close
            goal,cap=m.lines(prem,0.,0.,i%2,True,m.Bid('plus1'))
            state,_=m.place(d,prem,float(goal),float(cap),i%2)
            cross=(d.h[d.at<m.CONT]>=float(goal)).any() and d.o[0]<=float(cap)
            row.update(touch=bool(cross),proof=bool(state=='filled' and d.o[0]<=float(cap)))
        out[d.key]=row
    return out


def prepare():
    with TemporaryDirectory() as d:
        path=Path(d)
        cap=path/'p.csv'
        cap.write_bytes(download(URL))
        names=p.tickers(cap)
        h=hashlib.sha256()
        current=dict(covered=False)
        try:
            p.retrieve(cap,path/'raw')
            tape=[]
            for i,code in enumerate(names):
                raw=(path/'raw'/f'{i:03d}.json').read_bytes()
                h.update(hashlib.sha256(raw).digest())
                tape.append([code,summarize(raw,i)])
            current=dict(covered=True,matched=h.hexdigest()==SAMPLE,tape=tape)
        except Exception as exc:
            print('CLOCK_REFERENCE_MISSING',type(exc).__name__,flush=True)
        LOCAL.write_text(json.dumps(current,allow_nan=False))


if __name__=='__main__':prepare()
