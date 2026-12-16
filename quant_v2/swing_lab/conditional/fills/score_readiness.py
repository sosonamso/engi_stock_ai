"""Does the existing encrypted daily series contain a usable traded-value field?"""
from collections import deque
import csv
import io
import json
import numpy as np
import clean
from ...evaluate import emit

ASOF=('20261214','20261215','20261216')


def market_values(payload):
    r=csv.reader(io.StringIO(payload.decode('utf8')))
    if next(r)!=clean.COLUMNS:raise ValueError('amount schema')
    values={}
    for row in r:
        key=(int(row[1]=='KOSDAQ'),row[2].encode('ascii'))
        if key in values:raise ValueError('duplicate amount')
        values[key]=tuple(int(row[j]) if row[j].isdigit() else 0 for j in (9,8,7,6,5))
    return values


def check(history,keys):
    """Traded value in won must be present on all 21 relevant sessions."""
    if len(history)!=21:raise ValueError('history')
    v=np.asarray([[h.get(k,(0,)*5) for k in keys] for h in history],float)
    total,vol,price,low,high=v[-1].T
    valid=(v[:,:,0]>0).all(axis=0)
    today=total>0
    complete=(v[:,:,1]>0).all(axis=0)
    inrange=today&(vol*low<=total)&(total<=vol*high)
    real=(np.median(v[1:,:,0],axis=0)>=3.e9)&valid
    proxy=(np.median(v[1:,:,1]*v[1:,:,2],axis=0)>=3.e9)&complete
    return dict(eligible=len(keys),reported=int(today.sum()),regular=int(complete.sum()),
            within=int(inrange.sum()),value=int(valid.sum()),passValue=int(real.sum()),
            passProxy=int(proxy.sum()),same=int((real&proxy).sum()),
            priceTimesVolume=int(((price*vol==total)&today).sum()))


def attach(reader,root):
    history=deque(maxlen=21)
    keep={}
    def wrapped(day,payload,arr):
        x=reader(day,payload,arr)
        if '20261101'<=day<=ASOF[-1]:
            keys=x[0][2]
            history.append(market_values(payload))
            if day in ASOF:
                keep[day]=check(history,keys)
                (root/'amount_readiness.json').write_text(json.dumps(keep,allow_nan=False))
        return x
    return wrapped


def present(z):
    db=z.db
    stats=json.loads((db.root/'amount_readiness.json').read_text())
    if tuple(stats)!=ASOF:raise ValueError('amount dates')
    for day,d in stats.items():
        if day==ASOF[0]:
            s=db.sl(db.dates.index(day))
            assert s.stop-s.start==d['eligible']
            assert z.f.only[s].sum()<=d['passValue']
        emit('rsAmountReady',date=day,**d)
    for day in ('20261123','20261124','20261125','20261126','20261127'):
        t=db.dates.index(day)
        mask=z.t==t
        assert mask.sum()>=100
        v=dict(eligible=mask.sum(),liquid=(mask&z.f.only[z.i]).sum(),r2=(mask&z.orig).sum(),
             available=(mask&z.liquid).sum(),extra=(mask&z.liquid&~z.orig).sum(),
             exact=(mask&(z.points==94)&z.liquid).sum(),rate=z.v.rate[t]*100)
        emit('rsValueWeek',date=day,**v)
