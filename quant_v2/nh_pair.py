"""Namuh-only dated session cache. Raw data remain on the runner or in a sealed draft."""
import json
import os
import re
import sys
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import nh_plug as nh
import nh_stage as stage
import posting
import collect

FIELDS=('acml_vol','frgn_ntby_qty','gigwan','program')
PREFIX='namuh_pair_v1_'
SAFE={'integer','amount','turnover unit','array','duplicate','missing day','ohlcv','instrument',
      'period close','no reference','difference','basis','share count','QUOTE_EMPTY','QUOTE_RETRIES',
      'flow absent','flow duplicate','flow invalid','volume','empty'}


def flow(rows,day):
    found=[r for r in rows if isinstance(r,dict) and nh.trading_date(r.get('bsop_date1'))==day]
    if not found:
        raise ValueError('flow absent')
    values={tuple(stage.number(r[k]) for k in FIELDS) for r in found}
    if len(values)!=1:
        raise ValueError('flow duplicate')
    row=next(iter(values))
    if row[0]<0 or max(map(abs,row))>10**16:
        raise ValueError('flow invalid')
    return row


def daily_strength(bar,volume,halted=False):
    """Optional currentDaily field for the verified session, in provider units."""
    if not volume:
        return {'status':'halted' if halted else 'inactive'}
    x=bar.get('cttr')
    if x is None or (isinstance(x,str) and not x.strip()):
        return {'status':'missing'}
    if type(x) not in (str,int,float):
        return {'status':'invalid'}
    raw=str(x).strip()
    if len(raw)>40 or not re.fullmatch(r'\+?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?(?:[ \t]*%)?',raw):
        return {'status':'invalid'}
    value=Decimal(raw.rstrip('%').strip().replace(',',''))
    return dict(status='observed' if value else 'zero',raw=raw,value=format(value,'f'))


def read_one(q,d,code,item):
    result={'item':item}
    try:
        daily=q.fetch(code,'currentDaily',20)
        bar=stage.by_date(daily.get('Output_0'),d)
        if not bar:
            raise ValueError('missing day')
        result['bar']=bar
        series={}
        if stage.number(bar['acml_vol']):
            series=q.fetch(code,'period',20)
            result['candle']=stage.by_date(series.get('Output_1',[]),d)
            result['info']=series.get('Output_0')
        result['price']=stage.make_row(d,code,item,daily,series)
        # Only pair.json keeps this optional field. No additional quotes or retries.
        result['strength']=daily_strength(bar,result['price']['ACC_TRDVOL'],item[2])
        for k in ('bar','candle','info'):
            result.pop(k,None)
    except (KeyError,TypeError,ArithmeticError,ValueError,nh.Unavailable) as exc:
        result['price_error']=str(exc) if str(exc) in SAFE else type(exc).__name__
    try:
        rows=q.fetch(code,'currentInvestor',20).get('Output_0') or []
        result['flow']=flow(rows,d)
    except (KeyError,TypeError,ArithmeticError,ValueError,nh.Unavailable) as exc:
        result['flow_error']=str(exc) if str(exc) in SAFE else type(exc).__name__
    return result


def summarize(data):
    counts=Counter()
    errors=Counter()
    for code,r in data.items():
        m,_,halted=r['item']
        counts[m]+=1
        p=r.get('price')
        f=r.get('flow')
        if p:
            counts['bars']+=1
            counts['unverified_amount']+=int('NH_TURNOVER_STATUS' in p)
            counts['traded' if p['ACC_TRDVOL'] else 'no_trade']+=1
        else:
            errors['bar '+r['price_error']]+=1
            counts['halted_gap']+=int(halted)
        if f is not None:
            counts['flows']+=1
            if p and p['ACC_TRDVOL']:
                counts['paired']+=1
                counts['volume_diff']+=int(f[0]!=p['ACC_TRDVOL'])
        else:
            errors['flow '+r['flow_error']]+=1
            if p and p['ACC_TRDVOL']:
                counts['traded_gap']+=1
                counts['ordinary_gap']+=int(code.endswith('0'))
    return counts,errors


def needs_retry(row):
    price=row.get('price')
    return price is None or bool(price['ACC_TRDVOL'] and
        (not row.get('flow') or row['flow'][0]<=0))


def fetch(folder,day):
    path=folder/'pair.json'
    if path.exists():
        previous=json.loads(path.read_bytes())
        if previous['day']!=day:
            raise ValueError('stale')
        data=previous['data']
        items={code:r['item'] for code,r in data.items()}
        codes=sorted(c for c in data if needs_retry(data[c]))
        print('PAIR_RETRY',day,len(codes),flush=True)
        if not codes:
            return
    else:
        items=nh.roster()
        data={}
        codes=sorted(items)
    q=nh.Quotes()
    def read(c):
        return read_one(q,day,c,items[c])
    with ThreadPoolExecutor(max_workers=6) as pool:
        for off in range(0,len(codes),100):
            batch=codes[off:off+100]
            for k,r in zip(batch,pool.map(read,batch)):
                if k in data and not r.get('price') and data[k].get('price'):
                    if r.get('flow') and r['flow'][0]>0:
                        data[k]['flow']=r['flow']
                        data[k].pop('flow_error',None)
                else:
                    data[k]=r
            if off%500==0:
                print('PAIR_PROGRESS',day,len(data),*map(dict,summarize(data)),flush=True)
        gaps=[k for k,r in data.items() if needs_retry(r)]
        if len(gaps)<=300:
            for k,r in zip(gaps,pool.map(read,gaps)):
                if r.get('price') and (r.get('flow') or not data[k].get('flow')):
                    data[k]=r
    print('PAIR_CALLS',q.count,flush=True)
    print('PAIR_DAILY_STRENGTH',day,dict(Counter(
        r.get('strength',{}).get('status','unavailable') for r in data.values())),flush=True)
    (folder/'pair.json').write_text(json.dumps(dict(day=day,data=data,queried=collect.today().isoformat()),allow_nan=False))


def save(folder,day):
    from vault import Draft
    raw=(folder/'pair.json').read_bytes()
    obj=json.loads(raw)
    data=obj['data']
    counts,errors=summarize(data)
    if obj['day']!=day or min(counts[m] for m in collect.MARKETS)<300:
        raise ValueError('universe')
    print('PAIR_SUMMARY',day,len(data),dict(counts),dict(errors),flush=True)
    store=Draft()
    key=os.environ['KRX_TOKEN'].strip()
    if not key or len(store.assets)>=990:
        raise ValueError('storage')
    if not store.read(PREFIX+day,key):
        store.write(PREFIX+day,key,{'pair.json':raw})
    print('PAIR_ARCHIVED',day,flush=True)


def main():
    folder=Path(os.environ['NH_STAGE'])
    if sys.argv[1]=='plan':
        folder.mkdir(mode=0o700)
        day=posting.target(collect.today())
        (folder/'plan.json').write_text(json.dumps({'target':day}))
        print('PAIR_TARGET',day)
        return
    day=json.loads((folder/'plan.json').read_text())['target']
    if day:
        {'fetch':fetch,'save':save}[sys.argv[1]](folder,day)


if __name__=='__main__':
    os.umask(0o077)
    try:
        main()
    except Exception as exc:
        print('PAIR_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
