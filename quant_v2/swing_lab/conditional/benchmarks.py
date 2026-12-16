"""One-off public references. Fetch without account credentials, before restoration."""
import csv
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import io
import json
import re
import numpy as np

PRICE='https://fchart.stock.naver.com/sise.nhn?symbol={}&timeframe=day&count=4500&requestType=0'
INDEX={'KOSPI':'34ff090182cb0374f105da8ec7802dc8b00d985805753a0bea8237a5f8733990',
       'KOSDAQ':'32993b2b5db598f4860bd527dc4652cb9284cfdbc25f7e77e331e2d29c759fdd'}
ROOT='https://raw.githubusercontent.com/sosonamso/engi_stock_ai/{}/theme_ticker_map.csv'
# Dated commits. Korean local date, require a strictly earlier public file.
THEMES={
    '20260501':('5321d78cfdcbe3cd5e6e9e3e3af76124f6c73a9c','34002f2935dbf458646e97a14c946f0c91cf0e8c7448f8e61b95f4e63eac0216'),
    '20260602':('d71afb77e48ca63f36a614b6f7915b77ca43a60f','08c7ddf4042f705606eaba69b6668ff5a8cc40a17835e2c8f41b3af15cbcf9cf'),
    '20260701':('52d2dae6b2a1c038dc1d6ff4191b420d0cf5b8d0','ab0b23a5df44c98638126a28f6386b3140326fd4ccffcad9e9a44169342a87b9'),
    '20260801':('1d8469ffb8f9668cffdedd8d307fa83997c8526b','bb84810d82abc77ed03074a6f2798d233a955629b87d12d3f8c5c501e2852c60'),
    '20260901':('185fbe3505a7d4562d2c44af206721eb4840d8fd','79c67b42f191d5126f0c4600e30fcaaa071a2ee4542b2caf0907aba01da143a0')}


def parse_price(payload,key):
    matches=re.findall(r'data="([^"]+)"',payload.decode('latin1'))
    items=[[t[0],*map(float,t[1:5])] for t in (z.split('|') for z in matches) if '20150101'<=t[0]<='20261214']
    msg='\n'.join(k+''.join('|%.2f'%i for i in q) for k,*q in items)
    if len(items)!=2933 or sha256(msg.encode()).hexdigest()!=INDEX[key]:
        raise ValueError('changed benchmark')
    return items


def parse_theme(payload,day):
    if sha256(payload).hexdigest()!=THEMES[day][1]:raise ValueError('changed constituent file')
    source=csv.DictReader(io.StringIO(payload.decode('utf-8-sig')))
    book={}
    for r in source:
        book.setdefault(r['ticker'],[]).append((r['name'].replace(' ',''),int(r['theme_no'])))
    return book


def download(url):
    with urlopen(url,timeout=30) as r:
        if r.status!=200:raise ValueError('unavailable')
        return r.read(2000000)


def public():
    values={}
    for key in INDEX:
        try:values[key]=parse_price(download(PRICE.format(key)),key)
        except (OSError,ValueError) as e:print('INDEX_UNAVAILABLE',key,type(e).__name__,flush=True)
    info={}
    for day,(sha,digest) in THEMES.items():
        info[day]=parse_theme(download(ROOT.format(sha)),day)
    Path('rs_index.json').write_text(json.dumps(values,allow_nan=False))
    Path('rs_membership.json').write_text(json.dumps(info))
    print('PUBLIC_REFERENCES',len(values),len(info),flush=True)


def attach(frames,root):
    history=json.loads(Path('rs_membership.json').read_text())
    offset=0
    with (root/'membership').open('wb') as w:
        for frame,names in frames:
            day,px,keys,x,_=frame
            if day<='20261214':
                ids=np.flatnonzero(np.isfinite(x).all(1))
                if len(ids)>=2:
                    stamp=max((u for u in history if u<day),default=None)
                    if stamp:
                        book=history[stamp]
                        rows=[(offset+j,g) for j,i in enumerate(ids)
                              for name,g in book.get(keys[i][1].decode('ascii'),())
                              if name==names[keys[i]].replace(' ','')]
                        np.asarray(rows,'<i4').tofile(w)
                    offset+=len(ids)
            yield frame,names


def index_moves(db):
    # Sector-specific benchmark substituted nowhere. Missing intervals remain NaN.
    from .features import true_range
    items=json.loads(Path('rs_index.json').read_text())
    clock=np.full((db.days,2,3),np.nan)
    for j,key in enumerate(INDEX):
        if not items.get(key):continue
        m={q[0]:q[1:] for q in items[key]}
        data=np.array([m.get(day,[np.nan]*4) for day in db.dates])
        o,h,l,c=data.T
        tr=true_range(c[None,:],h[None,:],l[None,:])[0]
        for t in range(20,db.days):
            for col,d in enumerate([1,5]):
                z=tr[t-d-14:t-d].mean()
                if z>0:clock[t,j,col]=(c[t]-c[t-d])/z
            clock[t,j,2]=c[t]/c[t-1]-1
    return clock


if __name__=='__main__':public()
