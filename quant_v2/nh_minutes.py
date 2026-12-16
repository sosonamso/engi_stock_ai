"""Manual regular-session price audit. Same fixed TLS host and token source
as the daily quote collector. No balance, order, account, archive or file
access in the coverage probe. Emit only ranges, field checks and counts.

Official schema: www.nhplug.com/openapi-docs/krstock/llms-full.txt
"""
from collections import Counter
from dataclasses import dataclass
import http.client
import json
from pathlib import Path
import re
import sys
import time

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import nh_plug as nh
from nh_stage import number

URL=nh.PREFIX+'period'
END='20261216'


def request_body(code,step,count,end):
    if (not re.fullmatch('[0-9A-Z]{6}',code) or step not in (1,5,15,30)
            or not 1<=count<=2000 or (end and (not nh.trading_date(end)==end or not '20100104'<=end<=END))):
        raise ValueError('parameters')
    p=dict(market_cd='KRX',iem_cd=code,view_main_yn='Y',gubun='5',xtick=str(step),
           array_cnt=str(count),today_cls_code='0',fake_tick='1',sur_flag='0',
           out1_scale_change='0',out2_scale_change='0')
    if end:p['edate']=end
    return json.dumps(dict(Input_0=p)).encode('ascii')


class HeaderView:
    """Read only the two documented continuation headers. Never log them."""
    def __init__(self,client):
        self.client=client
        self.more=''
    def request(self,*args,**kwargs):
        return self.client.request(*args,**kwargs)
    def getresponse(self):
        r=self.client.getresponse()
        if r.getheader('cts_flag','').strip()=='Y':
            v=r.getheader('cts','')
            if 0<len(v)<=2048 and v.isascii() and v.isprintable():
                self.more=v
        return r


class Pages:
    def __init__(self):
        self.quotes=nh.Quotes()
        self.conn=http.client.HTTPSConnection(nh.HOST,8443,timeout=18,context=nh.TLS)
        self.calls=0
        self.started=time.monotonic()

    def get(self,code,step,count,end='',cursor=''):
        payload=request_body(code,step,count,end)
        view=HeaderView(self.conn)
        if self.calls>=4000 or time.monotonic()-self.started>=2250:
            raise nh.Unavailable('BUDGET')
        token=self.quotes.slot()
        headers={'Authorization':'Bearer '+token,'Content-Type':'application/json; charset=UTF-8'}
        if cursor:
            if not (len(cursor)<=2048 and cursor.isascii() and cursor.isprintable()):
                raise ValueError('cursor')
            headers.update(cts_flag='Y',cts=cursor)
        self.calls+=1
        try:
            status,obj=nh.request(view,URL,payload,headers)
        except (OSError,http.client.HTTPException):
            self.conn.close()
            raise nh.Unavailable('NETWORK') from None
        if status!=200:
            raise nh.Unavailable('HTTP')
        part=obj.get('Output_1') or []
        if not isinstance(part,list) or len(part)>3000:raise ValueError('array')
        meta=obj.get('Output_0') or {}
        if isinstance(meta,dict):
            key=str(meta.get('iem_cd','')).strip()
            if key and key!=code and key!='A'+code:raise ValueError('identity')
        return part,view.more

    def end(self):
        self.conn.close()


@dataclass(frozen=True)
class Bar:
    day:str
    clock:int
    o:int
    h:int
    l:int
    c:int
    v:int


def parse(record):
    day=nh.trading_date(record.get('bsop_date',''))
    at=str(record.get('bsop_time','')).strip().replace(':','')
    if not day or not re.fullmatch('[0-9]{5,6}',at):raise ValueError('time')
    at=at.zfill(6)
    hh,mm,ss=int(at[:2]),int(at[2:4]),int(at[4:])
    if hh>=24 or mm>=60 or ss:raise ValueError('hour')
    values=[number(record[k]) for k in ('stck_oprc','stck_hgpr','stck_lwpr','stck_prpr','vol')]
    o,h,l,c,v=values
    if not (0<l<=min(o,c)<=max(o,c)<=h and v>=0):raise ValueError('price')
    return Bar(day,(hh-9)*60+mm,*values)


def summarize(raw):
    q=Counter(rows=len(raw))
    prices=[]
    days=set()
    seen=set()
    for row in raw:
        if nh.trading_date(row.get('bsop_date')):q['dated']+=1
        clock=str(row.get('bsop_time','')).strip()
        if clock:q['stamped']+=1
        if re.fullmatch('[0-9:]{1,9}',clock):q['width'+str(len(clock))]+=1
        if re.fullmatch('[0-9:]{1,9}',clock) and clock.replace(':','')[-2:]=='00':q['zeroSec']+=1
        try:bar=parse(row)
        except (ValueError,ArithmeticError,KeyError) as exc:
            tag=str(exc)
            q[tag if tag in ('time','hour','price','integer') else 'field']+=1
            continue
        days.add(bar.day)
        if (bar.day,bar.clock) in seen:q['duplicates']+=1
        seen.add((bar.day,bar.clock))
        prices.append(bar)
    if not prices:return dict(q)
    def times(d):return {b.clock for b in prices if b.day==d}
    q.update(days=len(days),valid=len(prices),pos=sum(b.v>0 for b in prices),
             firstTime=min(b.clock for b in prices),lastTime=max(b.clock for b in prices),
             sameDay=len(times(max(days))),initial=sum(0 in times(k) for k in days),
             closing=sum(390 in times(k) for k in days))
    return dict(q,first=min(days),last=max(days))


def probe():
    sample=nh.roster()
    codes=nh.sample_codes(sample)
    reader=Pages()
    try:
        for k,code in enumerate(codes):
            trials=[(1,500,''),(5,1000,END)]
            if not k:
                trials.extend([(1,1000,END),(1,1000,'20261030'),(5,1000,'20260331'),
                               (5,1000,'20250131'),(5,1000,'20200630'),(5,1000,'20161229')])
            for step,n,end in trials:
                raw,more=reader.get(code,step,n,end)
                z=summarize(raw)
                if not raw and (not end or end==END):
                    # Only test the smaller documented count if the wide page is empty.
                    raw,more=reader.get(code,step,60,end)
                    n=60
                    z=summarize(raw)
                z.update(market=sample[code][0],step=step,count=n,asked=end or 'latest',more=int(bool(more)))
                if more and not k and (not end or (end==END and step==5)):
                    extra,after=reader.get(code,step,n,end,more)
                    z['next']=summarize(extra)
                    z['moved']=int(after!=more)
                print('LABROW rsNHRange',json.dumps(z,separators=(',',':')),flush=True)
    finally:
        reader.end()
    print('LAB_COMPLETE nh_range',flush=True)


if __name__=='__main__':
    try:probe()
    except Exception as exc:
        label=str(exc)
        safe=('BUDGET','HTTP','NETWORK','identity','array','AUTH_REJECTED','NOT_CONFIGURED','TIME_LIMIT')
        print('NH_RANGE_ERROR',label if label in safe else type(exc).__name__,flush=True)
        sys.exit(1)
