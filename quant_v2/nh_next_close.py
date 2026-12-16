"""One-time regular-market close quality check. No account API.
The existing mixed public-symbol list contains no rank or cohort labels.
This step may not receive a repository token or the archive key.
"""
import datetime as dt
import json
import os
from pathlib import Path
import random
import sys
import time

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import nh_plug as nh
from nh_minutes import Pages,parse
from nh_stage import number,by_date

DAY='20261217'


def permitted(now):
    return now.astimezone(nh.KST).strftime('%Y%m%d%H%M')>=DAY+'1535'


def aligned(raw,day=DAY):
    row=by_date(raw.get('Output_0',[]),day)
    if not row:return []
    keys=('stck_oprc','stck_hgpr','stck_lwpr','stck_clpr','acml_vol','prdy_vrss')
    o,h,l,c,v,g=[number(row[k]) for k in keys]
    if not 0<l<=min(o,c)<=max(o,c)<=h or v<=0:return []
    return [o,h,l,c,v,abs(g)]


def quote(reader,code):
    # No stale day substitution. The latest page covers one regular day.
    rows,_=reader.get(code,1,500,'')
    values=[]
    for a in rows:
        try:v=parse(a)
        except (ValueError,ArithmeticError,KeyError,TypeError):continue
        if v.day==DAY and v.v>0:values.append([v.clock,v.o,v.h,v.l,v.c,v.v])
    check=aligned(reader.quotes.fetch(code,'currentDaily',4,all_hours=False))
    return dict(daily=check,minutes=values)


def collect():
    now=dt.datetime.now(dt.timezone.utc)
    if not permitted(now):raise ValueError('too_early')
    assert not os.environ.get('GH_TOKEN') and not os.environ.get('KRX_TOKEN')
    os.umask(0o077)
    root=Path(os.environ['RUNNER_TEMP'])/'nh-regular-minute-check'
    codes=json.loads((root/'universe.json').read_bytes())
    if not (isinstance(codes,list) and len(codes)==233 and codes==sorted(set(codes))
            and all(nh.CODE.fullmatch(x) for x in codes)):raise ValueError('universe')
    order=list(range(len(codes)))
    random.Random(6379).shuffle(order)
    rec=[None]*len(codes)
    reader=Pages()
    try:
        for i in order:
            if time.monotonic()-reader.started>=900:break
            try:rec[i]=quote(reader,codes[i])
            except (ValueError,nh.Unavailable):continue
    finally:reader.end()
    (root/'next.json').write_text(json.dumps(rec,separators=(',',':')))
    print('NH_FORWARD_DONE',reader.quotes.count,flush=True)


if __name__=='__main__':
    try:collect()
    except Exception as exc:
        print('NH_BARS_ERROR',type(exc).__name__,flush=True)
        sys.exit(1)
