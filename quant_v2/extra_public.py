"""Dated reference data only. No keys or KRX data in this step.
Flow source: K-Export Stars (kexportstars.com), CC BY 4.0, doi:10.5281/zenodo.21833374.
Use published, pinned snapshots only. No collection from authenticated web pages.
"""
import csv
import datetime as dt
import io
import json
import math
from pathlib import Path
import re
import time
import urllib.request

def get(repo,rev,path,limit=2_000_000):
    if not re.fullmatch('[0-9a-f]{40}',rev):
        raise ValueError('revision')
    for attempt in range(3):
        try:
            url=f'https://raw.githubusercontent.com/{repo}/{rev}/{path}'
            with urllib.request.urlopen(url,timeout=40) as r:
                raw=r.read(limit+1)
            if len(raw)>limit:raise ValueError('size')
            return raw.decode('utf-8-sig')
        except (TimeoutError,OSError):
            if attempt==2:raise
            time.sleep(2+attempt*3)

def kst(stamp):
    return dt.datetime.fromisoformat(stamp.replace('Z','+00:00')).astimezone(
        dt.timezone(dt.timedelta(hours=9))).strftime('%Y%m%d%H%M%S')

def industries(read):
    sec={}
    for r in csv.DictReader(io.StringIO(read)):
        code=r['Code'].strip()
        if re.fullmatch(r'KR7[0-9A-Z]{6}\d{3}',code) and r['Industry'].strip():
            if code[3:9] in sec:raise ValueError('duplicate security')
            sec[code[3:9]]=r['Industry'].strip()
    return sec

def flow(read,day):
    lines=read.splitlines()
    if not lines[0].startswith('#') or day not in lines[0]:raise ValueError('flow date')
    out={}
    for r in csv.DictReader(lines[1:]):
        code=r['ticker'].strip()
        if not re.fullmatch('[0-9A-Z]{6}',code):continue
        try:
            item=[int(r[k]) for k in ('last_close','f_5d_sh','i_5d_sh')]
        except (ValueError,TypeError):continue
        if item[0]<=0 or r['market'] not in ('KOSPI','KOSDAQ'):continue
        if code in out:raise ValueError('duplicate flow')
        daily=[int(r[k]) if r.get(k) and re.fullmatch('-?[0-9]+',r[k]) else None for k in ('f_1d_sh','i_1d_sh')]
        out[code]=item+[int(r['market']=='KOSDAQ'),*daily]
    return out

def earnings(data,asof):
    out={}
    for code,v in data['companies'].items():
        if not re.fullmatch('[0-9A-Z]{6}',code):continue
        q={}
        for r in v.get('quarters',[]):
            end,fil=r.get('end') or '',r.get('filed') or ''
            if not re.fullmatch(r'20\d\d-(03-31|06-30|09-30|12-31)',end):continue
            if re.fullmatch(r'20\d\d-\d\d-\d\d',fil) and end<fil and fil.replace('-','')<=asof:
                q[end]=r
        if not q:continue
        end=max(q)
        prior=str(int(end[:4])-1)+end[4:]
        if prior not in q or end<'2026-03-31':continue
        now,old=q[end],q[prior]
        a,b,c,d=now.get('revenue'),old.get('revenue'),now.get('operatingIncome'),old.get('operatingIncome')
        if not all(isinstance(n,(float,int)) and math.isfinite(n) for n in (a,b,c,d)) or min(a,b)<=0:continue
        out[code]=[a/b-1,c/a-d/b,end.replace('-','')]
    return out

def sources():
    plan=json.loads(Path('extra_dates.json').read_text())
    (t1,h1),(t2,h2)=plan['inds']
    assert max(kst(t1),kst(t2))<'20260511000000'
    sector=industries(get('kyoujinkim/Intra_Trader',h1,'data/kr/sector.csv'))
    check=get('osammi83/new_valuation',h2,'eps_cache.csv')
    naver={r['ticker']:r['naver_sector'].strip() for r in csv.DictReader(io.StringIO(check))
           if r['naver_sector'].strip() and r['asof_date']<='2026-05-09'}
    common=set(naver)&set(sector)
    audit=[len(sector),len(set(sector.values())),len(naver),len(common),
           sum(sector[k]==naver[k] for k in common),len(set(naver.values()))]
    print('REF_CHECK',audit,flush=True)
    if min(len(sector),len(common)*4)<1800:raise ValueError('sector universe')
    flowsets={};fundsets={}
    for day,(stamp,sha) in plan['flow'].items():
        if day>='2026-12-11':continue
        try:
            s=get('james-brand/korea-market-data',sha,'data/foreign-flows-aggregates.csv')
            x=flow(s,day)
            if len(x)<1000:raise ValueError('short')
            flowsets[day.replace('-','')]=[kst(stamp),x]
        except (OSError,TimeoutError,KeyError,ValueError) as ex:
            print('FLOW_SKIP',day,type(ex).__name__,flush=True)
        time.sleep(.15)
    print('FLOWSETS',len(flowsets),flush=True)
    for stamp,sha in plan['dart'].items():
        try:
            s=get('mudlbum/stockpulse',sha,'data-store/fundamentals/kr.json',24_000_000)
            data=json.loads(s)
            pub=kst(stamp)
            x=earnings(data,pub[:8])
            print('DARTSET',pub,len(data['companies']),len(x),flush=True)
            if x:fundsets[pub]=x
        except (OSError,TimeoutError,KeyError,ValueError) as ex:
            print('DART_SKIP',stamp,type(ex).__name__,flush=True)
    with open('public_inputs.json','w') as f:
        json.dump([sector,audit,flowsets,fundsets],f,allow_nan=False)

if __name__=='__main__':
    sources()
