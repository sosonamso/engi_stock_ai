"""Bounded owner-only KRX market-data request. No other NH API.

The only input is a mixed list of public listing codes. Dates are fixed,
not derived from signals. The archive token and repository token must be
absent. Results are stored for the lifetime of this one job only.
"""
from collections import Counter
import gzip
import http.client
import json
import os
from pathlib import Path
import random
import sys
import time

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from nh_minutes import Pages,parse,END
from nh_stage import number
import nh_plug as nh

EARLIEST='20260901'
MAX_ROWS=2000


def pages(reader,code,interval,count,stop,limit):
    """Yield real observations while the documented cursor moves forward."""
    seen=set()
    cursor=''
    for i in range(limit):
        try:
            values,after=reader.get(code,interval,count,END,cursor)
        except nh.Unavailable as exc:
            if exc.args==('NETWORK',) and not i:
                break
            raise
        rows=[]
        for r in values:
            try:b=parse(r)
            except (ValueError,TypeError,KeyError,ArithmeticError):
                continue
            if b.day<=END and b.v>0:rows.append(b)
        if not rows:break
        yield rows
        if min(t.day for t in rows)<stop or not after or after in seen:break
        seen.add(after)
        cursor=after


def unique(blocks):
    ids={}
    bad=set()
    total=0
    for block in blocks:
        for b in block:
            total+=1
            k=b.day,b.clock
            if k in ids and ids[k]!=b:bad.add(b.day)
            ids[k]=b
    return [ids[k] for k in sorted(ids) if k[0] not in bad],total-len(ids),len(bad)


def public_depth(reader,roster):
    count=MAX_ROWS
    for i,code in enumerate(nh.sample_codes(roster)):
        for interval in (1,5,15):
            # At most one bounded look-back per public clock check.
            scan=list(pages(reader,code,interval,count,EARLIEST,21 if interval==1 else 7))
            if not scan and count>1000:
                count=1000
                scan=list(pages(reader,code,interval,count,EARLIEST,21 if interval==1 else 7))
            bars,dupes,bad=unique(scan)
            dates={b.day for b in bars}
            result=dict(market=roster[code][0],step=interval,count=count,pages=len(scan),
                        rows=len(bars),days=len(dates),duplicates=dupes,conflict=bad,
                        first=min(dates) if dates else '',last=max(dates) if dates else '')
            print('LABROW rsDepth',json.dumps(result,separators=(',',':')),flush=True)
            if interval==1 and not scan:raise ValueError('coverage')
    return count


def daily_check(quotes,code):
    """Both daily price bases. Never request a fund, account or order."""
    result={}
    for label,all_hours in (('regular',False),('whole',True)):
        resp=quotes.fetch(code,'currentDaily',40,all_hours=all_hours)
        entries=resp.get('Output_0') or []
        if not isinstance(entries,list) or len(entries)>100:raise ValueError('array')
        days={}
        for entry in entries:
            d=nh.trading_date(entry.get('bsop_date',''))
            if not d or not EARLIEST<=d<=END:continue
            if d in days:raise ValueError('duplicate')
            try:
                o,h,l,c,v=[number(entry[k]) for k in
                           ('stck_oprc','stck_hgpr','stck_lwpr','stck_clpr','acml_vol')]
            except (ArithmeticError,KeyError,ValueError,TypeError):continue
            if 0<l<=min(o,c)<=max(o,c)<=h and v>0:days[d]=[o,h,l,c,v]
        result[label]=days
    return result


def request():
    assert not os.environ.get('GH_TOKEN') and not os.environ.get('KRX_TOKEN')
    os.umask(0o077)
    root=Path(os.environ['RUNNER_TEMP'])/'nh-regular-minute-check'
    codes=json.loads((root/'universe.json').read_bytes())
    if not (isinstance(codes,list) and 80<=len(codes)<=680 and codes==sorted(set(codes))
            and all(nh.CODE.fullmatch(v) for v in codes)):raise ValueError('universe')
    items=nh.roster()
    reader=Pages()
    indices=list(range(len(codes)))
    random.Random(6379).shuffle(indices)
    q=Counter(total=len(codes))
    try:
        count=public_depth(reader,items)
        # Same look-back cap per member. Nothing depends on the observed
        # return or the symbol's position in a private ranking.
        limit=min(12,3600//len(codes)-2)
        q.update(perIssue=limit,requestSize=count)
        for i in indices:
            if time.monotonic()-reader.started>2100 or reader.calls>3850:
                q['budgetStop']+=1
                break
            code=codes[i]
            if code not in items:
                q['noMaster']+=1
                continue
            bars,dup,bad=unique(pages(reader,code,1,count,EARLIEST,limit))
            q.update(tried=1,duplicates=dup,conflicts=bad)
            if not bars:
                q['empty']+=1
                continue
            with gzip.open(root/('series%d.gz'%i),'wt',encoding='ascii',compresslevel=1) as fp:
                json.dump([[b.day,b.clock,b.o,b.h,b.l,b.c,b.v] for b in bars],fp,separators=(',',':'))
            q.update(loaded=1,rows=len(bars))
            # Same public set, same date range, no credentials on disk.
            try:
                history=daily_check(reader.quotes,code)
            except (nh.Unavailable,ValueError):
                q['noDailyCheck']+=1
                history=None
            if history is not None:
                with gzip.open(root/('history%d.gz'%i),'wt',encoding='ascii',compresslevel=1) as fp:
                    json.dump(history,fp,separators=(',',':'))
                q['dailyPairs']+=1
            if q['loaded']%50==0:print('BATCH_COUNT',q['loaded'],flush=True)
    finally:reader.end()
    q['requests']=reader.calls
    q['quoteCalls']=reader.quotes.count
    print('LABROW rsRequests',json.dumps(q,separators=(',',':')),flush=True)


if __name__=='__main__':
    try:request()
    except Exception as exc:
        safe=('BUDGET','HTTP','NETWORK','identity','array','TIME_LIMIT','coverage','universe')
        print('NH_BARS_ERROR',str(exc) if str(exc) in safe else type(exc).__name__,flush=True)
        sys.exit(1)
