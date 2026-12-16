"""Time-aware name-and-code join for public financial statements."""
import bisect
import datetime as dt
import json
import os
from pathlib import Path
import numpy as np


WIDTH=11


def ordinal(ymd):
    return dt.date(int(ymd[:4]),int(ymd[4:6]),int(ymd[6:])).toordinal()


def releases(records):
    # A later correction of an older period must not replace a newer report.
    # Compare accelerations only Q2 vs Q1 and Q3 vs Q2 on the same basis.
    index={}
    for code,reports in records.items():
        accepted={}
        dates,values=[],[]
        last=-1
        for stamp,seq,name,items in reports:
            if seq<last:
                continue
            if seq==last and dates[-1]==stamp:
                items=None
            prev=accepted.get(seq-1)
            x=None
            if items:
                dsales=deps=np.nan
                if seq%4 in (2,3) and prev and prev[0]==name and prev[1][0]==items[0]:
                    dsales=items[1]-prev[1][1]
                    if items[5] is not None and prev[1][5] is not None:
                        deps=items[5]-prev[1][5]
                x=[ordinal(stamp),seq,*items,dsales,deps]
                assert len(x)==WIDTH
            dates.append(stamp)
            values.append((name,x))
            accepted[seq]=(name,items) if items else None
            last=seq
        index[code]=(dates,values)
    return index


def record(table,code,name,before,now):
    if code not in table:
        return
    dates,items=table[code]
    j=bisect.bisect_left(dates,before)-1
    if j<0:
        return
    issuer,cols=items[j]
    if issuer!=name.replace(' ','') or not cols or now-cols[0]>175:
        return
    if now<=cols[0]:
        raise ValueError('unpublished filing')
    return cols


def connect(frames,root):
    source=Path(os.environ['RUNNER_TEMP'],'lead_public_releases.json')
    table=releases(json.loads(source.read_text()))
    history=[]
    with (root/'statements').open('wb') as f:
        for frame,names in frames:
            d,px,keys,x,_=frame
            history.append(d)
            ok=np.flatnonzero(np.isfinite(x).all(1))
            if d<='20261214' and len(ok)>1:
                out=np.full((len(ok),2,WIDTH),np.nan)
                if d>='20210401':
                    before=(d,history[-6] if len(history)>=6 else '')
                    now=ordinal(d)
                    for i,k in enumerate(ok):
                        key=keys[k]
                        code=key[1].decode('ascii')
                        for j,b in enumerate(before):
                            v=record(table,code,names[key],b,now)
                            if v:
                                out[i,j]=v
                out.tofile(f)
            yield frame,names
