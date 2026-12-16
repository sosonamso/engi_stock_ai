"""Which definition of a day is consistent with the minute bars?"""
from collections import Counter,defaultdict
import json
import gzip
import numpy as np
from ...evaluate import emit
from .venues import normal


def align(d,archive,regular,whole):
    p=[int(d.o[0]),int(max(d.h)),int(min(d.l)),int(d.close),int(d.volume)]
    def match(x,y):
        return [int(a==b) for a,b in zip(x,y)]
    m=match(p,regular)
    ar=match(archive,regular)
    aw=match(archive,whole)
    v=int(p[4])
    return dict(n=1,prices=int(all(m[:4])),volume=m[4],both=int(all(m)),lower=int(v<regular[-1]),
                greater=int(v>regular[-1]),sameRegular=int(all(ar)),sameWhole=int(all(aw)),
                priceReg=int(all(ar[:4])),priceWhole=int(all(aw[:4])),
                regVolume=ar[-1],wholeVolume=aw[-1],bothVolumes=int(regular[-1]==whole[-1]),
                archiveVolume=int(v==archive[-1]),onlyPrice=int(p[:4]==list(archive[:4])),
                closed=int(d.closed),start=int(d.at[0]==0),
                rel=100*v/regular[-1],prior=100*v/archive[-1])


def audit(root,db):
    dates={d:t for t,d in enumerate(db.dates)}
    ranked={(s,t) for t in range(1,db.days) for s in db.sid[db.top[t-1]]}
    out=defaultdict(list)
    for s in range(db.lut.shape[1]):
        path=root/('history%d.gz'%s)
        if not path.exists():continue
        with gzip.open(path,'rt') as f:daily=json.load(f)
        series=defaultdict(list)
        with gzip.open(root/('series%d.gz'%s),'rt') as f:
            for day,*z in json.load(f):series[day].append(z)
        for day,buf in series.items():
            if day not in dates:continue
            t=dates[day]
            prior=db.ohlcv[t,s]
            if not prior[4] or day not in daily['regular'] or day not in daily['whole']:continue
            d=normal(day,buf)
            if not d:continue
            row=align(d,prior,daily['regular'][day],daily['whole'][day])
            out['any'].append(row)
            out['old' if day<'20261214' else 'recent'].append(row)
            out[day].append(row)
            if (s,t) in ranked:
                out['rank'].append(row)
                if db.allowed[t-1]:out['pass'].append(row)
    for key,a in sorted(out.items()):
        if len(a)<10:continue
        m=Counter()
        for q in a:m.update(q)
        for k in ('rel','prior'):
            m[k]=np.percentile([q[k] for q in a],[5,50,95])
        emit('rsBasis',group=key,**m)
