"""Optional, bounded, read-only audit for a short rolling chart window.

Run separately with a frozen PUBLIC cap list, outside the private stock lab.
There is no broker API or order submission. The provider's retention is
short. A changed window won't reproduce the historical observations. Never
distribute the downloaded candles. Stop on a rate limit or denied access.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen

MANIFEST='113db6f6a82c68e10419a0d02426a00684229b5e93231b0b0be33625966860ab'
SNAPSHOT='3832a5b799f8ccf4cf7c4f06743c9dea661e00e1'
URL='https://api.stock.naver.com/chart/domestic/item/{}/minute?startDateTime=202612080900&endDateTime=202612161530'
N=40


def tickers(source):
    payload=Path(source).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=MANIFEST:raise ValueError('April public cap list')
    rows=list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
    parts=[]
    for board in ('KOSPI','KOSDAQ'):
        pool=[r for r in rows if r['market'].startswith(board) and re.fullmatch('[0-9]{5}0',r['ticker'])]
        pool.sort(key=lambda r:-float(r['market_cap']))
        parts.append([r['ticker'] for r in pool[:N]])
    ids=[a for pair in zip(*parts) for a in pair]
    assert len(set(ids))==2*N
    return ids


def retrieve(source,folder):
    path=Path(folder)
    path.mkdir(exist_ok=True,mode=0o700)
    count=0
    for i,s in enumerate(tickers(source)):
        target=path/('%03d.json'%i)
        if target.exists():continue
        if count:time.sleep(1.5)
        with urlopen(URL.format(s),timeout=25) as response:
            if response.status!=200:raise ValueError('public data')
            raw=response.read(1600000)
        x=json.loads(raw)
        if not isinstance(x,list) or len(x)>8000:raise ValueError('candles')
        target.write_bytes(raw)
        count+=1
        if count%10==0:print('Received public series',count,flush=True)
    print('Series in public pilot',len(list(path.glob('*.json'))),flush=True)


if __name__=='__main__':
    import sys
    retrieve(*sys.argv[1:])
