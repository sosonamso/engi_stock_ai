"""Only two fixed public Korean funds, without any credentials. No price logs."""
import json
from hashlib import sha256
from pathlib import Path
import re
import os
from urllib.request import urlopen
import numpy as np
from ..benchmarks import PRICE

MOBILE='https://m.stock.naver.com/api/stock/{}/price?pageSize=60&page={}'
TICKERS=('069500','229200')
CHECK=('a2e51c95d4d53cb13a7caddcd7fd2e84760e55d7efb4d7bc08e23f5bf18f1665',
       '9814a077b1c5d0316345bb187045ba1b1ff6d66ed8d7edf154f8b780cab4e303')
EARLY='20151201'
END='20261214'


def read(url):
    with urlopen(url,timeout=35) as f:
        if f.status!=200:raise ValueError('price service')
        return f.read(1000000)


def check(x,digest):
    if len(x)!=2706 or x[0][0]!=EARLY or x[-1][0]!=END:raise ValueError('date')
    if sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()!=digest:
        raise ValueError('public price series differs')
    dates=[r[0] for r in x]
    a=np.asarray([r[1:] for r in x],int)
    if a.shape!=(2706,10) or np.min(a)<=0 or dates!=sorted(set(dates)):raise ValueError('order')
    o,h,l,c=a[:,:4].T
    if np.any(o%5) or np.any(c%5):raise ValueError('order grid')
    if np.any(h<np.maximum(o,c)) or np.any(l>np.minimum(o,c)):raise ValueError('raw OHLC')
    # Neither version of the high/low is used in the investment experiment.
    scale=a[:,5:9]/a[:,:4]
    if np.abs(scale-scale[:,3:4]).max()>=.001:raise ValueError('open/close alignment')
    return a


def fetch(sym,reader=read,references=None):
    if sym not in TICKERS:raise ValueError('unrecognized series')
    matches=re.findall(r'data="([^"]+)"',reader(PRICE.format(sym)).decode('latin1'))
    adj={t:list(map(int,q[:5])) for t,*q in (x.split('|')for x in matches) if EARLY<=t<=END}
    raw={}
    for page in range(1,51):
        records=json.loads(reader(MOBILE.format(sym,page)))
        if not isinstance(records,list) or not records:raise ValueError('daily table')
        for r in records:
            t=r['localTradedAt'].replace('-','')
            if not EARLY<=t<=END:continue
            if t in raw:raise ValueError('duplicate date')
            if references is not None:
                references[t]=int(r['closePrice'].replace(',',''))-int(r['compareToPreviousClosePrice'].replace(',',''))
            raw[t]=[int(r[k+'Price'].replace(',',''))for k in ('open','high','low','close')]+[
                int(r['accumulatedTradingVolume'])]
        if EARLY in raw:break
    if set(raw)!=set(adj):raise ValueError('observation count')
    rows=[[t,*raw[t],*adj[t]]for t in sorted(raw)]
    check(rows,CHECK[TICKERS.index(sym)])
    return rows


def location():
    return Path(os.environ['RUNNER_TEMP'])/'public-fund-quotes'/'fixed_funds.json'


def save():
    dest=location()
    dest.parent.mkdir(mode=0o700,exist_ok=True)
    data=[]
    for sym in TICKERS:
        data.append(fetch(sym))
        print('ETF_SERIES_OK',len(data),len(data[-1]),flush=True)
    dest.write_text(json.dumps(data))


def load(dates,path=None):
    rows=json.loads(Path(path or location()).read_text())
    if len(rows)!=2:raise ValueError('incomplete')
    start=int(np.searchsorted(dates,EARLY))
    tape=np.full((len(dates),2,10),np.nan)
    for i,h in enumerate(CHECK):
        a=check(rows[i],h)
        if [r[0] for r in rows[i]]!=list(dates[start:]):raise ValueError('calendar')
        tape[start:,i]=a
    return tape


if __name__=='__main__':
    os.umask(0o077)
    save()
