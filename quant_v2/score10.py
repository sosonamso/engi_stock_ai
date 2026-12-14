"""Apply an EngiStock rank model to one complete eligible cross section, offline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


VERSION='rank10.v1'
PREFIX='ml10v1_'
FAMILIES=('linear','cubic','cross')


def percentiles(x):
    """Map each full column to (-1, 1) with average ranks for exact ties."""
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError('complete cross-section required')
    n=len(x)
    order=np.argsort(x,axis=0,kind='stable')
    v=np.take_along_axis(x,order,axis=0)
    ix=np.arange(1,n+1)[:,None]
    head=np.ones((1,x.shape[1]),bool)
    gap=v[1:]!=v[:-1]
    lo=np.maximum.accumulate(np.where(np.vstack((head,gap)),ix,0),axis=0)
    hi=np.minimum.accumulate(np.where(np.vstack((gap,head)),ix,n+1)[::-1],axis=0)[::-1]
    out=np.empty(x.shape,float)
    np.put_along_axis(out,order,(lo+hi-1)/n-1,axis=0)
    return out


def basis(z,family):
    """Legendre basis on daily ranks. Cross terms use the first eight positions."""
    if family not in FAMILIES:
        raise ValueError('unknown model')
    l1=z*np.sqrt(3.)
    if family=='linear':
        return l1
    blocks=[l1,(3*z*z-1)*np.sqrt(5.)/2,(5*z*z*z-3*z)*np.sqrt(7.)/2]
    if family=='cross':
        a,b=np.triu_indices(min(8,z.shape[1]),1)
        blocks.append(l1[:,a]*l1[:,b])
    return np.column_stack(blocks)


def coefficients(model):
    cols=model['features']
    if (model['version']!=VERSION or len(cols)!=len(set(cols)) or not cols
            or len(model['columns'])!=50 or min(cols)<0 or max(cols)>=50):
        raise ValueError('model schema')
    coef=np.array(model['weights'],float)
    expected=basis(np.zeros((2,len(cols))),model['family']).shape[1]
    if coef.shape!=(expected,) or not np.isfinite(coef).all():
        raise ValueError('model terms')
    return coef


def predict(model,x):
    """x contains the 50 original factors in training order, one row per security."""
    coef=coefficients(model)
    if x.ndim!=2 or x.shape[1]!=50 or len(x)<100:
        raise ValueError('expected whole daily universe')
    z=percentiles(x[:,model['features']])
    return basis(z,model['family']) @ coef


def sorted_rows(model,arr):
    import factors
    if model['columns']!=list(factors.NAMES) or arr.dtype!=factors.DTYPE:
        raise ValueError('input schema')
    score=predict(model,arr['values'])
    order=np.lexsort((arr['market'],arr['ticker'],-arr['values'][:,44],-score))
    return score,order


def latest(store,key):
    import feature_store as fs
    import factors
    import panel
    _,_,plan,done,hashes=fs.partitions(store,panel.baseline())
    if not plan or list(plan)[-1] not in done:
        raise ValueError('incomplete archive')
    label=list(plan)[-1]
    data,meta=fs.checked(store,key,label,hashes[label],done[list(plan)[-2]] if len(plan)>1 else '')
    day=meta['last']
    return day,factors.load(data[day+'.npy'])


def read_model(store,key,asof):
    raw=store.read(PREFIX+asof,key)['model.json']
    model=json.loads(raw)
    if model['asof']!=asof:
        raise ValueError('vintage mismatch')
    coefficients(model)
    return model,hashlib.sha256(raw).hexdigest()


def score_archive(store,key,asof=None):
    if not asof:
        labels=[n.split('-')[0][len(PREFIX):] for n in store.assets if n.startswith(PREFIX)]
        asof=max(d for d in labels if d.isdigit() and len(d)==8)
    model,digest=read_model(store,key,asof)
    day,arr=latest(store,key)
    if day<model['asof']:
        raise ValueError('future model')
    score,order=sorted_rows(model,arr)
    return model,digest,day,arr,score,order


def save_csv(path,model,day,arr,score,order):
    import factors
    with Path(path).open('x',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(['date','market','ticker','rank','score','model_asof'])
        for j,i in enumerate(order,1):
            w.writerow([day,factors.MARKETS[arr['market'][i]],arr['ticker'][i].decode('ascii'),
                        j,format(score[i],'.12g'),model['asof']])


def offline_model(archive,key):
    """Verify and open the owner's downloaded encrypted model without GitHub access."""
    import re
    from vault import unseal,unpack
    path=Path(archive)
    match=re.fullmatch(r'(ml10v1_([0-9]{8}))-[0-9]+-([0-9a-f]{64})[.]es1',path.name)
    if not match or not key or path.stat().st_size>1024*1024:
        raise ValueError('encrypted model path')
    blob=path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=match[3]:
        raise ValueError('download checksum')
    data=unpack(unseal(key,match[1],blob))
    model=json.loads(data['model.json'])
    if model['asof']!=match[2]:
        raise ValueError('date mismatch')
    coefficients(model)
    return model,hashlib.sha256(data['model.json']).hexdigest()


def main():
    import os
    from vault import Draft
    p=argparse.ArgumentParser()
    p.add_argument('--encrypted',help='Open a downloaded model locally instead of querying GitHub')
    p.add_argument('--asof',help='Model date, default newest available')
    p.add_argument('--csv',help='Optional new private local score file')
    p.add_argument('--model',help='Optional new private local JSON file')
    args=p.parse_args()
    if os.getenv('GITHUB_ACTIONS') and (args.csv or args.model):
        raise ValueError('file export is local only')
    key=os.environ['KRX_TOKEN'].strip()
    if args.encrypted:
        if args.csv or args.asof:
            raise ValueError('use --encrypted with --model only')
        model,digest=offline_model(args.encrypted,key)
    else:
        model,digest,day,arr,score,order=score_archive(Draft(),key,args.asof)
    if args.model or args.csv:
        (Path(__file__).parent/'data').mkdir(exist_ok=True)
    if args.model:
        with Path(args.model).open('x',encoding='utf-8') as f:
            json.dump(model,f,allow_nan=False,sort_keys=True,separators=(',',':'))
    if args.encrypted:
        print('MODEL_OK',model['asof'],len(model['features']),digest)
        return
    if args.csv:
        save_csv(args.csv,model,day,arr,score,order)
    print('SCORE_OK',model['asof'],day,len(arr),len(model['features']),digest)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('SCORE_FAILED',type(exc).__name__)
        sys.exit(1)
