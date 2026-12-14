"""One-off KRX investor-series depth check. Aggregate output only, no quote persistence."""
import datetime as dt
import http.client
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import nh_plug as nh

SAMPLES={'KOSPI':('005930','000660','005380'),'KOSDAQ':('035900','041510','039030')}
CLOSED=set(Path(__file__).with_name('closed.txt').read_text().split())
FIELDS=('frgn_ntby_qty','gigwan','program')
ASOF=dt.datetime.now(nh.KST).strftime('%Y%m%d')


def value(x):
    v=str(x).strip().replace(',','')
    if re.fullmatch(r'[+-]?[0-9]{1,20}(?:\.[0-9]+)?',v):
        return Decimal(v)
    return None


def dates(r):
    return [nh.trading_date(r.get('bsop_date'+i)) for i in ('1','2')]


def get(client,code,size,cursor='',daily=None):
    if not any(code in group for group in SAMPLES.values()) or not 1<=size<=999:
        raise ValueError()
    if cursor and (len(cursor)>2048 or not cursor.isascii() or not cursor.isprintable()):
        raise ValueError()
    args={'market_cd':'KRX','iem_cd':code,'array_cnt':str(size)}
    path='/krstock/quote/v1/currentInvestor'
    if daily:
        if daily not in (('KRX','Y'),('KRX','N'),('UNT','Y'),('UNT','N'),('NXT','N')):
            raise ValueError()
        args.update(market_cd=daily[0],view_main_yn=daily[1])
        path='/krstock/quote/v1/currentDaily'
    body=json.dumps({'Input_0':args}).encode()
    headers={'Content-Type':'application/json; charset=UTF-8','Authorization':'Bearer '+client.slot()}
    if cursor:
        headers.update(cts=cursor,cts_flag='Y')
    conn=http.client.HTTPSConnection(nh.HOST,8443,context=nh.TLS,timeout=15)
    try:
        conn.request('POST',path,body,headers)
        res=conn.getresponse()
        raw=res.read(2_000_001)
        flag=res.getheader('cts_flag','').strip().upper()
        token=res.getheader('cts','')
        if res.status in (401,403,429):
            raise nh.Unavailable('HTTP_'+str(res.status))
        if res.status!=200 or len(raw)>2_000_000:
            return [],'HTTP_'+str(res.status),''
        obj=json.loads(raw.decode('utf-8-sig'))
    finally:
        conn.close()
    rows=obj.get('Output_0')
    if not isinstance(rows,list) or not rows or not all(isinstance(r,dict) for r in rows):
        return [],'EMPTY',''
    if flag=='Y':
        return rows,'NEXT' if token else 'NO_CURSOR',token
    if str(obj.get('rsp_cd','')).strip() in ('00165','00218','XA109'):
        return rows,'MORE_CODE',token
    return rows,'END' if flag=='N' else 'NO_FLAG',''


def window(rows):
    return sorted({day for row in rows for day in dates(row) if day and day<=ASOF})


def query(client,code,size,follow):
    rows=[]
    cursor=''
    seen=set()
    for page in range(1,41):
        batch,stop,cursor=get(client,code,size,cursor)
        if page>1 and batch and window(batch) and set(window(batch))<=set(window(rows)):
            stop='REPEATED_DATES'
            break
        rows.extend(batch)
        if not follow or not cursor or stop not in ('NEXT','MORE_CODE'):
            break
        if cursor in seen:
            stop='REPEATED_CURSOR'
            break
        seen.add(cursor)
    else:
        stop='PAGE_LIMIT'
    days=window(rows)
    return rows,(size,len(rows),page,stop,len(days),days[0] if days else '-',days[-1] if days else '-')


def report(client,code,tag,rows):
    daily=client.fetch(code,'currentDaily',60).get('Output_0',[])
    price={nh.trading_date(x.get('bsop_date')):value(x.get('stck_clpr')) for x in daily}
    price.pop('',None)
    pairs=[dates(row) for row in rows]
    print('INV_DATES',tag,'widths',*[sorted({len(str(r.get('bsop_date'+i,'')).strip()) for r in rows}) for i in '12'],
          'same',sum(bool(a) and a==b for a,b in pairs),'total',len(rows))
    for idx in (0,1):
        days=[d[idx] for d in pairs]
        used={d:r for d,r in zip(days,rows) if d and d<=ASOF}
        if not used:
            continue
        first=min(used)
        last=max(used)
        current=dt.datetime.strptime(first,'%Y%m%d').date()
        expected=set()
        while current.strftime('%Y%m%d')<=last:
            day=current.strftime('%Y%m%d')
            if current.weekday()<5 and day not in CLOSED:
                expected.add(day)
            current+=dt.timedelta(days=1)
        overlap=price.keys() & used.keys()
        matched=sum(price[d] is not None and price[d]==value(used[d].get('stck_prpr')) for d in overlap)
        print('INV_CAL',tag,idx+1,first,last,'unique',len(used),'duplicates',sum(bool(d) for d in days)-len(used),
              'gaps',len(expected-used.keys()),'extra',len(used.keys()-expected),'close_matches',matched,len(overlap))
        if idx and all(a==b for a,b in pairs):
            continue
        for k in FIELDS:
            good={day:value(row.get(k)) for day,row in used.items() if value(row.get(k)) is not None}
            active=[d for d in good if good[d]]
            print('INV_FIELD',tag,idx+1,k,'numeric',len(good),min(good,default='-'),max(good,default='-'),
                  'nonzero',len(active),min(active,default='-'),max(active,default='-'),
                  'positive',sum(x>0 for x in good.values()),'negative',sum(x<0 for x in good.values()))
        all_fields=[d for d,r in used.items() if all(value(r.get(k)) is not None for k in FIELDS)]
        recent=[d for d in sorted(used,reverse=True) if any(value(used[d].get(k)) not in (None,0) for k in FIELDS)]
        print('INV_TOGETHER',tag,idx+1,len(all_fields),min(all_fields,default='-'),max(all_fields,default='-'),
              'latest_active',max(recent,default='-'))


def equivalent(a,b):
    return a is not None and b is not None and abs(a)==abs(b)


def compare(client,tag,code,base,mode):
    rows,stop,_=get(client,code,60,daily=mode)
    prices={nh.trading_date(r.get('bsop_date')):r for r in rows}
    prices.pop('',None)
    days=sorted(prices.keys() & base.keys())
    print('INV_COMPARE',tag,*mode,stop,len(days),'price',sum(equivalent(value(base[d].get('stck_prpr')),value(prices[d].get('stck_clpr'))) for d in days),
          'volume',sum(equivalent(value(base[d].get('acml_vol')),value(prices[d].get('acml_vol'))) for d in days),
          'difference',sum(equivalent(value(base[d].get('prdy_vrss')),value(prices[d].get('prdy_vrss'))) for d in days))
    if mode!=('KRX','Y') or len(days)<6:
        return
    for k,l in [('stck_prpr','stck_clpr'),('acml_vol','acml_vol')]:
        a=[value(base[d].get(k)) for d in days]
        b=[value(prices[d].get(l)) for d in days]
        shifts=[sum(equivalent(x,b[i+offset]) for i,x in enumerate(a) if 0<=i+offset<len(b)) for offset in (-2,-1,0,1,2)]
        print('INV_SHIFT',tag,k,'nonzero',sum(bool(x) for x in a),'matches',shifts,
              'scales',[sum(bool(x and y and abs(x)//f==abs(y)) for x,y in zip(a,b)) for f in (10,100,1000)])
    print('INV_INTERNAL',tag,'price_change',sum(equivalent(value(base[d].get('prdy_vrss')),abs(value(base[d]['stck_prpr']))-abs(value(base[last]['stck_prpr']))) for last,d in zip(days,days[1:]) if value(base[d].get('stck_prpr')) and value(base[last].get('stck_prpr'))))


def main():
    master=nh.roster()
    client=nh.Quotes()
    done=0
    for market,codes in SAMPLES.items():
        for i,code in enumerate(codes):
            tag=market+str(i+1)
            if code not in master or master[code][0]!=market or master[code][2]:
                continue
            full,stat=query(client,code,999,False)
            data={dates(r)[0]:r for r in full if dates(r)[0]}
            print('INV_COUNT',tag,*stat)
            if not data:
                continue
            today=data[max(data)]
            print('INV_LATEST',tag,max(data),'nonzero',*[bool(value(today.get(k))) for k in FIELDS])
            second=[str(r.get('bsop_date2','')).strip() for r in full]
            print('INV_SECOND',tag,'zeros',sum(value(x)==0 for x in second),'unique',len(set(second)),
                  'digits',sum(x.isdigit() for x in second),'mmdd',sum(re.sub('[^0-9]','',x).endswith(dates(r)[0][-4:]) for r,x in zip(full,second)))
            for n in ([20,998] if not i else [998]):
                check,stat=query(client,code,n,False)
                print('INV_COUNT',tag,*stat)
                overlapping={dates(r)[0]:r for r in check if dates(r)[0] in data and dates(r)[0]!=ASOF}
                print('INV_OVERLAP',tag,n,len(overlapping),'same',*[sum(value(r.get(k))==value(data[d].get(k)) for d,r in overlapping.items()) for k in FIELDS])
            for mode in (('KRX','Y'),('KRX','N'),('UNT','Y'),('UNT','N'),('NXT','N')):
                compare(client,tag,code,data,mode)
            done+=1
    print('INV_COMPLETE',done,'requests',client.count)
    if done!=6:
        raise nh.Unavailable('INCOMPLETE')


if __name__=='__main__':
    try:
        main()
    except nh.Unavailable as exc:
        print('INV_STOP',exc.args[0] if re.fullmatch('[A-Z_0-9]{1,32}',str(exc)) else 'API')
        sys.exit(1)
    except Exception as exc:
        print('INV_STOP',type(exc).__name__)
        sys.exit(1)
