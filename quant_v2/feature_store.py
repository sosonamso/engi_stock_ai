"""Private feature partitions, incremental replay and private SQLite export."""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np

import collect
import factors
import panel
from vault import Draft

PREFIX='f501_'
PATTERN=re.compile(r'^(f501_\d{4}(?:\d{4})?)-\d+-[0-9a-f]{64}\.es1$')
SCHEMA=hashlib.sha256('|'.join(factors.NAMES).encode()).hexdigest()


def feature_index(store):
    found={}
    for name in sorted(store.assets):
        matched=PATTERN.fullmatch(name)
        if matched:
            label=matched[1]
            if label in found:
                raise ValueError('duplicate feature partition')
            found[label]=name
    return found


def partitions(store,groups):
    names,fp,hist,daily=panel.chain(store,groups)
    if len(hist)!=len(groups):
        raise ValueError('incomplete panel')
    plan=OrderedDict()
    for source in hist+daily:
        part=source.split('_')[1].split('Q')[0]
        plan.setdefault(PREFIX+part,[]).append(source)
    done=feature_index(store)
    if set(done)!=set(list(plan)[:len(done)]):
        raise ValueError('feature gap')
    # Commit to every preceding input, including the full history of daily deltas.
    digest=hashlib.sha256((SCHEMA+fp).encode())
    provenance={}
    for label,sources in plan.items():
        for source in sources:
            digest.update(names[source].encode())
        provenance[label]=digest.hexdigest()
    return names,fp,plan,done,provenance


def inputs(store,key,sources,names,fp,prev,groups):
    for source in sources:
        files,st=panel.load_bundle(store,key,source,fp,names[prev] if prev else '')
        if source.startswith(panel.HIST):
            expected=[d for d in groups[source[len(panel.HIST):]] if d not in collect.CLOSED]
        else:
            expected=[source[len(panel.DAILY):]]
        if st['sessions']!=expected:
            raise ValueError('input calendar')
        yield source,files,st
        prev=source


def checked(store,key,label,provenance,parent):
    obj=store.read(label,key)
    meta=json.loads(obj['meta.json'])
    if (meta['label']!=label or meta['provenance']!=provenance or meta['parent']!=parent
            or meta['columns']!=list(factors.NAMES) or meta['markets']!=list(factors.MARKETS)):
        raise ValueError('feature lineage')
    return obj,meta


def empty():
    return dict(days=0,rows=0,complete=0,missing=[0]*50,markets=[0,0],prior=[0,0],unavailable=[0,0])


def record(t,arr,coverage):
    values=arr['values']
    if arr.dtype!=factors.DTYPE or np.isinf(values).any() or (arr['market']>1).any():
        raise ValueError('feature format')
    if len(arr)!=len(set(zip(arr['market'].tolist(),arr['ticker'].tolist()))):
        raise ValueError('duplicate feature keys')
    miss=np.isnan(values)
    t['rows']+=len(arr)
    t['days']+=1
    t['complete']+=int(np.sum(~miss.any(1)))
    t['missing']=(np.array(t['missing'])+miss.sum(0)).tolist()
    for m,(prior,valid) in enumerate(coverage):
        t['markets'][m]+=int(np.sum(arr['market']==m))
        t['prior'][m]+=prior
        t['unavailable'][m]+=prior-valid


def brief(tag,stats):
    print(tag,json.dumps(stats,sort_keys=True,separators=(',',':')),flush=True)


def pack_days(engine,stream,totals):
    files,days={},{}
    block=empty()
    for src,inp,st in stream:
        for day in st['sessions']:
            arr,coverage,bench=engine.push(day,inp[day+'.csv'])
            record(totals,arr,coverage)
            record(block,arr,coverage)
            latest=empty()
            record(latest,arr,coverage)
            days[day]=dict(rows=len(arr),coverage=coverage,
                           benchmark=[float(v) if np.isfinite(v) else None for v in bench])
            files[day+'.npy']=factors.dump(arr)
        if (totals['rows']!=st['counts'].get('eligible',0) or totals['days']!=st['counts']['days']
                or len(arr)!=st['recent'].get('eligible',0) or engine.last!=st['day']):
            raise ValueError('eligible count mismatch')
    return files,days,block,latest


def same_result(old,new):
    # AES-GCM and SHA-256 authenticate the stored bytes. Numerical replay can
    # differ by a few ulps between runner CPU vector implementations of log.
    if old==new:
        return True
    a,b=factors.load(old),factors.load(new)
    return (a.dtype==b.dtype==factors.DTYPE and a.shape==b.shape
            and np.array_equal(a['market'],b['market'])
            and np.array_equal(a['ticker'],b['ticker'])
            and np.allclose(a['values'],b['values'],rtol=1e-10,atol=1e-12,equal_nan=True))


def run(store,key,groups=None):
    groups=groups or panel.baseline()
    names,fp,plan,done,source_hash=partitions(store,groups)
    labels=list(plan)
    n=len(done)
    if n==len(labels):
        last=labels[-1]
        _,meta=checked(store,key,last,source_hash[last],done[labels[-2]] if n>1 else '')
        brief('FEATURES_CURRENT '+meta['last'],meta['totals'])
        return meta['totals']
    totals=empty()
    engine=factors.Window()
    previous=parent=''
    if n:
        # All historical years plus every twentieth daily delta are checkpoints.
        start=n-1
        while not checkpoint(labels,start):
            start-=1
        cached,meta=checked(store,key,labels[start],source_hash[labels[start]],done[labels[start-1]] if start else '')
        engine=factors.Window.restore(cached)
        if engine.last!=meta['last'] or engine.n!=meta['totals']['days']:
            raise ValueError('checkpoint mismatch')
        previous=plan[labels[start]][-1]
        parent=done[labels[start]]
        totals=meta['totals']
        for old in labels[start+1:n]:
            saved,meta=checked(store,key,old,source_hash[old],parent)
            stream=inputs(store,key,plan[old],names,fp,previous,groups)
            rebuilt,_,_,_=pack_days(engine,stream,totals)
            if totals!=meta['totals'] or any(not same_result(saved[k],v) for k,v in rebuilt.items()):
                raise ValueError('daily replay mismatch')
            parent,previous=done[old],plan[old][-1]
    for i in range(n,len(labels)):
        label=labels[i]
        if len(store.assets)>=990:
            raise RuntimeError('archive capacity')
        print('FACTOR_BUILD',label,flush=True)
        stream=inputs(store,key,plan[label],names,fp,previous,groups)
        data,days,block,latest=pack_days(engine,stream,totals)
        if checkpoint(labels,i):
            data.update(engine.snapshot())
        meta=dict(label=label, columns=factors.NAMES, markets=factors.MARKETS, parent=parent,
                  last=engine.last,provenance=source_hash[label],sessions=days,totals=totals,block=block)
        data['meta.json']=json.dumps(meta,allow_nan=False,separators=(',',':')).encode()
        store.write(label,key,data)  # download, authenticate and compare before advancing
        previous=plan[label][-1]
        parent=feature_index(store)[label]
        brief('FACTOR_PART '+label,block)
    brief('FACTOR_TOTAL',totals)
    brief('FACTOR_LAST '+engine.last,latest)
    return totals


def checkpoint(labels,i):
    if len(labels[i])==len(PREFIX)+4:
        return True
    return sum(len(x)==len(PREFIX)+8 for x in labels[:i+1])%20==0


def sql_rows(day,arr):
    for m,t,values in zip(arr['market'],arr['ticker'],arr['values'].tolist()):
        # sqlite3 maps IEEE NaN to SQL NULL. No imputation.
        yield (day,factors.MARKETS[int(m)],t.decode('ascii'),*values)


def export(store,key,destination=None,groups=None):
    """Verify all encrypted outputs, optionally construct a private database."""
    groups=groups or panel.baseline()
    _,_,plan,done,source_hash=partitions(store,groups)
    if len(done)!=len(plan):
        raise ValueError('missing features')
    db=None
    if destination is not None:
        target=Path(destination)
        target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix('.partial.sqlite')
        if target.exists() or tmp.exists() or tmp==target:
            raise FileExistsError('choose new destination')
        db=sqlite3.connect(tmp)
        cols=', '.join(name+' REAL' for name in factors.NAMES)
        db.execute('CREATE TABLE features(date TEXT,market TEXT,ticker TEXT,'+cols+
                   ',PRIMARY KEY(date,market,ticker)) WITHOUT ROWID')
        db.execute('CREATE TABLE bench(date TEXT,market TEXT,b REAL,prior INTEGER,available INTEGER,PRIMARY KEY(date,market))')
        statement='INSERT INTO features VALUES ('+','.join('?' for _ in range(53))+')'
    totals=empty()
    parent=''
    try:
        for label,sources in plan.items():
            data,meta=checked(store,key,label,source_hash[label],parent)
            block=empty()
            dates=[]
            for s in sources:
                if s.startswith(panel.HIST):
                    dates.extend(d for d in groups[s[len(panel.HIST):]] if d not in collect.CLOSED)
                else:
                    dates.append(s[len(panel.DAILY):])
            if list(meta['sessions'])!=dates or meta['last']!=dates[-1]:
                raise ValueError('feature calendar')
            for day,stats in meta['sessions'].items():
                arr=factors.load(data[day+'.npy'])
                if len(arr)!=stats['rows']:
                    raise ValueError('daily count')
                record(totals,arr,stats['coverage'])
                record(block,arr,stats['coverage'])
                if db:
                    db.executemany(statement,sql_rows(day,arr))
                    for i,m in enumerate(factors.MARKETS):
                        db.execute('INSERT INTO bench VALUES (?,?,?,?,?)',(day,m,stats['benchmark'][i],*stats['coverage'][i]))
            if block!=meta['block'] or totals!=meta['totals']:
                raise ValueError('quality audit')
            parent=done[label]
            if db:
                db.commit()
            brief('FACTOR_VERIFIED '+label,block)
        if db:
            if db.execute('pragma integrity_check').fetchall()!=[('ok',)]:
                raise ValueError('database integrity')
            sql='SELECT count(*),'+','.join('count(*)-count('+k+')' for k in factors.NAMES)+' FROM features'
            if list(db.execute(sql).fetchone())!=[totals['rows'],*totals['missing']]:
                raise ValueError('sqlite column audit')
    finally:
        if db:
            db.close()
    if destination is not None:
        os.link(tmp,target)
        tmp.unlink()
    brief('FEATURE_RESTORE_OK',totals)
    return totals


if __name__=='__main__':
    try:
        key=os.environ['KRX_TOKEN'].strip()
        if not key:
            raise ValueError('empty key')
        vault=Draft()
        if len(sys.argv)==1:
            run(vault,key)
        elif sys.argv[1]=='--export':
            export(vault,key,sys.argv[2] if len(sys.argv)>2 else collect.DATA/'features.sqlite')
        elif sys.argv[1]=='--verify':
            export(vault,key)
        else:
            raise ValueError('usage')
    except Exception as err:
        import traceback
        print('FEATURE_FAILED',type(err).__name__,[f.lineno for f in traceback.extract_tb(err.__traceback__)])
        sys.exit(1)
