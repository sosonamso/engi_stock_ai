"""Isolated quotes step. It has neither archive credentials nor repository tokens."""
from collections import Counter
import datetime as dt
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from nh_plug import DAY, KST, Quotes, Unavailable, roster, sample_codes, trading_date


def number(x):
    s=str(x).strip().replace(',', '')
    if not re.fullmatch(r'[+-]?\d{1,22}(?:\.0+)?',s):
        raise ValueError('integer')
    return int(Decimal(s))


def scaled_amount(x, volume, low, high):
    """Accept only an unambiguous unit consistent with the daily trading range."""
    v=number(x)
    if v<=0:
        raise ValueError('amount')
    # No rounding up of tiny or missing amounts.
    fits=[q for q in (1,1000,1000000) if v*q<=high*volume and (v+1)*q>low*volume]
    if len(fits)!=1:
        raise ValueError('turnover unit')
    return v*fits[0],fits[0]


def by_date(rows,day):
    if not isinstance(rows,list):
        raise ValueError('array')
    matches=[row for row in rows if isinstance(row,dict) and trading_date(row.get('bsop_date'))==day]
    if len(matches)>1:
        raise ValueError('duplicate')
    return matches[0] if matches else None


def make_row(day,code,item,daily,series):
    _,name,_=item
    bar=by_date(daily.get('Output_0'),day)
    rec=dict(BAS_DD=day,ISU_CD=code,ISU_NM=name)
    if not bar:
        raise ValueError('missing day')
    vol=number(bar['acml_vol'])
    close=number(bar['stck_clpr'])
    if vol==0 and close>=0:
        return dict(rec,TDD_CLSPRC=close,ACC_TRDVOL=0,ACC_TRDVAL=0)
    op,hi,lo=(number(bar[k]) for k in ('stck_oprc','stck_hgpr','stck_lwpr'))
    if vol<=0 or not 0<lo<=min(op,close)<=max(op,close)<=hi:
        raise ValueError('ohlcv')
    reported=number(bar['acml_tr_pbmn'])
    if reported<0:
        raise ValueError('amount')
    info=series.get('Output_0')
    if not isinstance(info,dict) or str(info.get('iem_cd','')).strip().removeprefix('A')!=code:
        raise ValueError('instrument')
    # Date-matched reference price resolves direction without guessing sign codes.
    candle=by_date(series.get('Output_1',[]),day)
    if candle is not None and number(candle['stck_prpr'])!=close:
        raise ValueError('period close')
    if candle and candle.get('stck_sdpr'):
        ref=number(candle['stck_sdpr'])
    elif trading_date(info.get('bsop_date'))==day and info.get('stck_sdpr'):
        ref=number(info['stck_sdpr'])
    else:
        raise ValueError('no reference')
    # A rounded or unscaled turnover is not a missing price. Preserve the
    # original value only in the encrypted source. Do not synthesize KRW.
    try:
        amount,unit=scaled_amount(reported,vol,lo,hi)
    except ValueError:
        if candle is None:
            raise ValueError('period close')
        amount=unit=None
        rec.update(NH_TURNOVER_STATUS='UNVERIFIED',NH_REPORTED_AMOUNT=reported,
                   NH_PERIOD_CLOSE=number(candle['stck_prpr']))
    diff=close-ref
    if ref<=0 or abs(diff)!=abs(number(bar['prdy_vrss'])):
        raise ValueError('difference')
    rate=Decimal(str(bar['prdy_ctrt']).strip().rstrip('%'))
    if not rate.is_finite() or abs(abs(Decimal(100)*diff/ref)-abs(rate))>Decimal('0.011'):
        raise ValueError('basis')
    # The metadata snapshot may belong to a newer date during morning retries.
    # Never copy the newer share count or market cap into an older session.
    sh=cap=None
    if trading_date(info.get('bsop_date'))==day:
        sh=number(info['lstn_stcn'])
        if sh<=0:
            raise ValueError('share count')
        cap=close*sh
    return dict(rec,TDD_OPNPRC=op,TDD_HGPRC=hi,TDD_LWPRC=lo,TDD_CLSPRC=close,
                ACC_TRDVOL=vol,ACC_TRDVAL=amount,CMPPREVDD_PRC=diff,
                FLUC_RT=str(abs(rate) if diff>=0 else -abs(rate)),LIST_SHRS=sh,
                MKTCAP=cap,NH_AMOUNT_UNIT=unit)


def fetch_one(client,code,item,day,issues=None):
    def missing(reason):
        if issues is not None:
            issues.append(reason)
        return None

    try:
        daily=client.fetch(code,'currentDaily',10)
        bar=by_date(daily.get('Output_0'),day)
        if bar is None:
            return missing('missing day')
        meta=client.fetch(code,'period',10) if number(bar['acml_vol'])>0 else {}
        return make_row(day,code,item,daily,meta)
    except (KeyError,ValueError,TypeError,InvalidOperation) as exc:
        allowed={'integer','amount','turnover unit','array','duplicate','missing day','ohlcv',
                 'instrument','period close','no reference','difference','basis','share count'}
        return missing(str(exc) if str(exc) in allowed else 'invalid field')
    except Unavailable as exc:
        if exc.args[0]=='QUOTE_EMPTY':
            return missing('empty response')
        raise


def collect_day(client,items,day):
    # Verify both regular sessions before doing a full-market sweep.
    samples=sample_codes(items)
    rows={}
    def batch(codes, mapper):
        def get(code):
            issues=[]
            value=fetch_one(client,code,items[code],day,issues)
            return value,issues
        first=list(mapper(get,codes))
        rows.update((c,v) for c,(v,_) in zip(codes,first))
        gaps=[c for c in codes if rows[c] is None and not items[c][2]]
        counts=Counter(reason for _,reasons in first for reason in reasons)
        if counts:
            print('NH_VALIDATION',json.dumps(counts,sort_keys=True),flush=True)
        if gaps:
            retry=list(mapper(get,gaps))
            rows.update((c,v) for c,(v,_) in zip(gaps,retry))
            print('NH_RETRY',len(gaps),'unresolved',sum(rows[c] is None for c in gaps),flush=True)
    batch(samples,map)
    if not all(rows.values()):
        raise Unavailable('ANCHOR_DATE_OR_FIELDS')
    codes=sorted(set(items)-set(samples))
    # A shared request timer enforces the limit across all worker connections.
    pool=ThreadPoolExecutor(max_workers=5)
    try:
        for i in range(0,len(codes),100):
            part=codes[i:i+100]
            batch(part,pool.map)
            if i%500==0:
                print('NH_PROGRESS',day,len(rows),len(items),flush=True)
            if sum(row is None and not items[c][2] for c,row in rows.items())>10:
                raise Unavailable('DATA_GAPS')
    finally:
        client.cancel.set()
        pool.shutdown(wait=True,cancel_futures=True)
    markets={'KOSPI':[],'KOSDAQ':[]}
    omitted=0
    for code in sorted(rows):
        market,name,halted=items[code]
        row=rows[code]
        if row is None:
            if not halted or day!=dt.datetime.now(KST).strftime('%Y%m%d'):
                omitted+=1
                continue
            # Explicit suspended marker. No fabricated trade or forward-filled close.
            row=dict(BAS_DD=day,ISU_CD=code,ISU_NM=name,ACC_TRDVOL=0,
                     ACC_TRDVAL=0,NH_STATUS='MASTER_HALTED')
        markets[market].append(row)
    if omitted:
        print('NH_UNRESOLVED',omitted,flush=True)
        raise Unavailable('DATA_GAPS')
    return markets


def run(folder):
    plan=json.loads((folder/'plan.json').read_text())
    day=plan.get('target')
    if not day:
        if os.environ.get('NH_SETUP_CHECK')=='yes':
            import nh_plug
            nh_plug.diagnostics()
        print('NH_NO_NEW_SESSION')
        return
    if not DAY.fullmatch(day):
        raise ValueError('date')
    if not all(os.environ.get(k,'').strip() for k in ('NHPLUG_APP_KEY','NHPLUG_APP_SECRET')):
        raise Unavailable('NOT_CONFIGURED')
    started=time.monotonic()
    items=roster()
    client=Quotes()
    result=collect_day(client,items,day)
    data=dict(day=day,provider='NH_PLUG',market='KRX',session='regular',markets=result)
    tmp=folder/'quotes.tmp'
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(folder/'quotes.json')
    print('NH_TURNOVER_UNVERIFIED',sum('NH_TURNOVER_STATUS' in r for rows in result.values() for r in rows))
    print('NH_COMPLETE',day,'rows',sum(map(len,result.values())),
          'calls',client.count,'seconds',round(time.monotonic()-started),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    try:
        run(Path(os.environ['NH_STAGE']))
    except Unavailable as e:
        print('::warning::NH_UNAVAILABLE',e.args[0],flush=True)
    except Exception as e:
        print('::warning::NH_STAGE_FAILED',type(e).__name__,flush=True)
