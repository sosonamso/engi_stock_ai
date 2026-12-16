"""DartLab, by eddmpython, CC BY 4.0. Download public snapshots WITHOUT credentials.

https://huggingface.co/datasets/eddmpython/dartlab-data
https://creativecommons.org/licenses/by/4.0/
Changes: match statement accounts to the disclosure index, bound filing delays,
compare current amounts to comparative amounts within the same disclosure.
Retrospective reconstruction. The dataset may not include superseded filings.
"""
from collections import Counter,defaultdict
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen

SHA='d165d19a300da938a81df57d403fe0b3f8410473'
URL='https://huggingface.co/datasets/eddmpython/dartlab-data/resolve/'+SHA+'/dart/scan/'
OBJECTS={
    'finance.parquet':(240122348,'259e923a78a7a712a5f83af63c25158fc9c9a6555dbdff323a3ae0c3111a9023'),
    'docsIndex.parquet':(194319559,'4cc24a3d7f78b7a1e99a7e67d3c60fb60cf6573045045bb98de82c8560134236')}
REPORTS={'Q1':(1,'11013','0331'),'Q2':(2,'11012','0630'),
         'Q3':(3,'11014','0930'),'annual':(4,'11011','1231')}
FIELDS=('ifrs-full_Revenue','dart_OperatingIncomeLoss','ifrs-full_BasicEarningsLossPerShare')
END='20261214'


def fetch(folder):
    for name,(size,digest) in OBJECTS.items():
        path=folder/name
        for attempt in range(3):
            try:
                h=hashlib.sha256()
                with urlopen(URL+name,timeout=100) as resp,path.open('wb') as f:
                    while part:=resp.read(1024*1024):
                        f.write(part)
                        h.update(part)
                        if f.tell()>size:
                            raise ValueError('public size')
                if path.stat().st_size!=size or h.hexdigest()!=digest:
                    raise ValueError('public digest')
                break
            except (OSError,ValueError):
                if attempt==2:
                    raise


def document(row):
    code,name,y,kind,period,doc=row
    if not (isinstance(name,str) and name.strip() and kind in REPORTS
            and re.fullmatch('[0-9]{14}',doc or '') and re.fullmatch('[0-9A-Z]{6}',code or '')):
        return
    q,report,mmdd=REPORTS[kind]
    when=doc[:8]
    if (when>END or str(period)!=str(y)+('' if q==4 else kind)
            or not 2021<=int(y)<=2026):
        return
    finish=dt.datetime.strptime(str(y)+mmdd,'%Y%m%d').date()
    day=dt.datetime.strptime(when,'%Y%m%d').date()
    age=(day-finish).days
    if age<=0:
        return
    return (code,name.replace(' ',''),str(y),report,doc),[when,int(y)*4+q,age]


def amounts(entries):
    """At most one pair per standard account. Never mix CFS with OFS."""
    if not entries:
        return
    fs='CFS' if 'CFS' in entries else 'OFS'
    v=entries[fs]
    if any(len(v.get(key,()))!=1 for key in FIELDS):
        return
    (sales,old),(profit,prior),(eps,prev)=[next(iter(v[key])) for key in FIELDS]
    if (not all(z is not None and math.isfinite(z) for z in (sales,old,profit,prior,eps,prev))
            or min(sales,old)<=0):
        return
    pct=eps/prev-1 if prev>0 else None
    return [int(fs=='CFS'),sales/old-1,profit/sales-prior/old,eps,prev,pct,profit/sales]


def build(folder):
    import duckdb
    db=duckdb.connect(config={'threads':2,'memory_limit':'1300MB','allow_unsigned_extensions':False,
                              'autoinstall_known_extensions':False,'autoload_known_extensions':False})
    # Use the local built-in reader on two hash-verified Parquet files.
    db.execute("load parquet")
    docs=db.execute("""select stockCode,corpName,"year",reportType,periodKey,docId
        from read_parquet(?) where sectionOrder=0 and "year">=2021""",
        [str(folder/'docsIndex.parquet')]).fetchall()
    history={}
    dup=set()
    counter=Counter(docs=len(docs))
    for row in docs:
        pair=document(row)
        if pair:
            k,meta=pair
            if k in history:
                dup.add(k)
            history[k]=meta
    counter['plausible']=len(history)
    facts=defaultdict(lambda:defaultdict(lambda:defaultdict(set)))
    sql="""select stockCode, replace(corp_name,' ',''),bsns_year,reprt_code,rcept_no,
                fs_div,account_id,try_cast(thstrm_amount as double),
                try_cast(case when reprt_code='11011' then frmtrm_amount else frmtrm_q_amount end as double)
            from read_parquet(?) where bsns_year>='2021' and currency='KRW'
                and fs_div in ('CFS','OFS') and sj_div in ('IS','CIS') and
                account_id in (?,?,?) and collect_status='collected'"""
    stream=db.execute(sql,[str(folder/'finance.parquet'),*FIELDS])
    while batch:=stream.fetchmany(10000):
        for row in batch:
            k=row[:5]
            if k in history:
                fs,account,a,b=row[5:]
                facts[k][fs][account].add((a,b))
    db.close()
    counter['matched']=len(facts)
    items=defaultdict(list)
    yearly=Counter()
    for key,(when,seq,age) in history.items():
        code,name,year,report,doc=key
        x=amounts(facts.get(key))
        if age>(110 if report=='11011' else 80) or key in dup:
            x=None
        if x:
            counter['usable']+=1
            counter['cfs']+=x[0]
            yearly[when[:4]]+=1
        items[code].append([when,seq,name,x])
    for z in items.values():
        z.sort(key=lambda v:(v[0],v[1]))
    counter['symbols']=len(items)
    if counter['usable']<30000 or len(items)<1800:
        raise ValueError('insufficient DART coverage')
    print('LABROW ldDart',json.dumps(dict(**counter,yearly=yearly,version=SHA)),flush=True)
    return items


def run():
    os.umask(0o077)
    if os.environ.get('KRX_TOKEN') or os.environ.get('GH_TOKEN'):
        raise RuntimeError('public-only phase')
    with tempfile.TemporaryDirectory(dir=os.environ['RUNNER_TEMP']) as folder:
        fetch(Path(folder))
        reports=build(Path(folder))
    Path(os.environ['RUNNER_TEMP'],'lead_public_releases.json').write_text(
        json.dumps(reports,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    run()
