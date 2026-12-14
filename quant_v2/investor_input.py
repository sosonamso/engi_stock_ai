"""Frozen research input for the 20-signal comparison. No orders or account calls."""
import csv
import http.client
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

if __name__=='__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import nh_plug as nh
import collect

START, END = '20221111','20261211'
LABEL='research_investor20_v1_'+END
DATES=set(collect.dates(START,END))-collect.CLOSED
FIELDS=('acml_vol','frgn_ntby_qty','gigwan','program')
PATTERN=re.compile(r'[+-]?[0-9]{1,19}(?:\.0+)?')
def eligible(store,key):
    import factors, feature_store as fs, panel
    _,_,plan,done,checks=fs.partitions(store,panel.baseline())
    codes=set()
    parent=''
    seen=set()
    for name in plan:
        if name>fs.PREFIX+END:
            break
        if name>=fs.PREFIX+START[:4]:
            files,meta=fs.checked(store,key,name,checks[name],parent)
            for day in meta['sessions']:
                if day in DATES:
                    seen.add(day)
                    x=factors.load(files[day+'.npy'])
                    codes.update(code.decode('ascii') for code in x['ticker'])
        parent=done[name]
    if seen!=DATES or not 500<=len(codes)<=4000 or not all(nh.CODE.fullmatch(x) for x in codes):
        raise ValueError('universe')
    return sorted(codes)

def clean(rows):
    """Keep the dated investor block only. No investor endpoint prices used for trading."""
    result={}
    for row in rows:
        if not isinstance(row,dict): continue
        d=nh.trading_date(row.get('bsop_date1'))
        if d not in DATES: continue
        fields=[str(row.get(k,'')).replace(',','').strip() for k in FIELDS]
        if not all(PATTERN.fullmatch(x) for x in fields): continue
        vals=tuple(int(x.split('.')[0]) for x in fields)
        if vals[0]<=0 or any(abs(x)>10**16 for x in vals): continue
        if d in result and result[d]!=vals: return []
        result[d]=vals
    return [(d,*v) for d,v in sorted(result.items())]

def series(client,code):
    if not nh.CODE.fullmatch(code): raise ValueError('invalid ticker')
    if not hasattr(client.local,'conn'):
        client.local.conn=http.client.HTTPSConnection(nh.HOST,8443,timeout=15,context=nh.TLS)
    conn=client.local.conn
    data=json.dumps(dict(Input_0=dict(market_cd='KRX',iem_cd=code,array_cnt='999'))).encode()
    for attempt in range(3):
        token=client.slot()
        try:
            status,obj=nh.request(conn,nh.PREFIX+'currentInvestor',data,
                    {'Authorization':'Bearer '+token,'Content-Type':'application/json; charset=UTF-8'})
        except (OSError,http.client.HTTPException):
            conn.close()
            status=503
        if status==200:
            rows=obj.get('Output_0')
            if not isinstance(rows,list) or not rows: return 'empty',[]
            out=clean(rows)
            return ('ok' if out else 'no_valid'),out
        if status in (401,403): raise nh.Unavailable('AUTH')
        if status==429:
            time.sleep(4+attempt*2)
        elif status>=500:
            time.sleep(2+attempt)
        else:
            return 'http',[]
    return 'retry_exhausted',[]

def stage(path):
    codes=(path/'codes').read_text().split()
    if not codes:
        print('I20_CACHED')
        return
    client=nh.Quotes()
    stats=Counter()
    with (path/'rows.csv').open('w',newline='') as f, ThreadPoolExecutor(max_workers=6) as pool:
        writer=csv.writer(f,lineterminator='\n')
        for off in range(0,len(codes),60):
            batch=codes[off:off+60]
            for code,(status,rows) in zip(batch,pool.map(lambda c:series(client,c),batch)):
                stats[status]+=1
                writer.writerows((code,*r) for r in rows)
                stats['rows']+=len(rows)
            if off%240==0:
                print('I20_FETCH',off+len(batch),len(codes),dict(stats),flush=True)
            if off>=180 and stats['ok']<.5*off: raise ValueError('coverage')
    print('I20_FETCH_DONE',client.count,dict(stats),flush=True)
    if stats['ok']<.7*len(codes) or stats['rows']<400000: raise ValueError('collection')
    (path/'counts').write_text(json.dumps(stats))

def main(path,job):
    if job=='fetch':
        stage(path)
        return
    from vault import Draft
    store=Draft()
    key=os.environ['KRX_TOKEN'].strip()
    if not key: raise ValueError('key')
    if job=='plan':
        path.mkdir(mode=0o700)
        codes=[] if store.read(LABEL,key) else eligible(store,key)
        (path/'codes').write_text('\n'.join(codes))
        print('I20_PLAN',len(codes),len(DATES),min(DATES),max(DATES),flush=True)
    elif job=='seal':
        if not (path/'codes').stat().st_size:
            if not store.read(LABEL,key): raise ValueError('cache')
            return
        counts=json.loads((path/'counts').read_bytes())
        body=(path/'rows.csv').read_bytes()
        if not body or body.count(b'\n')!=counts['rows'] or store.read(LABEL,key): raise ValueError('stamp')
        meta=dict(start=START,end=END,counts=counts,fields=FIELDS,queried=collect.today().isoformat(),
                  universe=len((path/'codes').read_text().split()))
        store.write(LABEL,key,{'rows.csv':body,'meta.json':json.dumps(meta).encode()})
        print('I20_RESTORED',counts['rows'],flush=True)
    else:
        raise ValueError('stage')

if __name__=='__main__':
    import traceback
    os.umask(0o077)
    try:
        main(Path(os.environ['I20_FOLDER']),sys.argv[1])
    except Exception as err:
        print('I20_FAILED',type(err).__name__,[frame.lineno for frame in traceback.extract_tb(err.__traceback__)])
        sys.exit(1)
