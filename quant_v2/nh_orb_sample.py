"""One-time matched sample of public listing codes; market quotes only."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import random
import sys
import time

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import nh_plug as nh
from nh_minute_sample import Pages,unique,pages
from nh_minutes import END
from nh_stage import number


def checks(q,code):
    items=q.fetch(code,'currentDaily',40,all_hours=False)['Output_0']
    if not isinstance(items,list) or len(items)>80:raise ValueError('daily')
    daily={}
    for r in items:
        d=nh.trading_date(r.get('bsop_date'))
        if not d or not '20261105'<=d<=END:continue
        if d in daily:raise ValueError('duplicate')
        try:
            o,h,l,c,v,g=[number(r[k]) for k in
                 ('stck_oprc','stck_hgpr','stck_lwpr','stck_clpr','acml_vol','prdy_vrss')]
        except (KeyError,TypeError,ArithmeticError,ValueError):continue
        if 0<l<=min(o,c)<=max(o,c)<=h and v>0:
            daily[d]=[o,h,l,c,v,abs(g)]
    return daily


def get():
    os.umask(0o077)
    assert not os.environ.get('GH_TOKEN') and not os.environ.get('KRX_TOKEN')
    root=Path(os.environ['RUNNER_TEMP'])/'nh-regular-minute-check'
    codes=json.loads((root/'open_set.json').read_text())
    if not (isinstance(codes,list) and len(codes)==len(set(codes))==400
            and all(nh.CODE.fullmatch(s) and s.endswith('0') and s.isdigit() for s in codes)):
        raise ValueError('public sample')
    roster=nh.roster()
    reader=Pages()
    ids=list(range(len(codes)))
    random.Random(345518).shuffle(ids)
    total=Counter(n=len(codes))
    try:
        for s in ids:
            if time.monotonic()-reader.started>2070 or reader.quotes.count>3600:
                total['budget']+=1
                break
            code=codes[s]
            if code not in roster:
                total['absent']+=1
                continue
            try:
                bars,dup,bad=unique(pages(reader,code,1,2000,'20261106',7))
                ref=checks(reader.quotes,code)
            except (nh.Unavailable,ValueError,KeyError):
                total['missing']+=1
                if total['missing']>4:break
                continue
            data=[[b.day,b.clock,b.o,b.h,b.l,b.c,b.v] for b in bars if b.day>'20261105']
            with gzip.open(root/('open%d.gz'%s),'wt',encoding='ascii',compresslevel=1) as fp:
                json.dump([data,ref],fp,separators=(',',':'))
            total.update(ok=1,overlap=dup,conflict=bad,minutes=len(data))
            if total['ok']%100==0:print('BATCH_COUNT',total['ok'],flush=True)
    finally:reader.end()
    total['calls']=reader.quotes.count
    print('LABROW rsOpenRead',json.dumps(total,separators=(',',':')),flush=True)
    if total['ok']<100:raise ValueError('coverage')


if __name__=='__main__':
    try:get()
    except Exception as exc:
        print('NH_BARS_ERROR',type(exc).__name__,flush=True)
        sys.exit(1)
