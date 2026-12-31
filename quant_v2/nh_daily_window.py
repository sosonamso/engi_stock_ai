"""Daily-only KRX history diagnostics. No accounts, streaming, or order endpoints."""
from pathlib import Path
from collections import Counter
import sys
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import datetime as dt
import http.client
import json
import time
import nh_plug as nh
import nh_pair
import nh_stage
import posting

MORE={'00165','00218','XA109'}

def request(q,code,n,continuation=None):
    if not nh.CODE.fullmatch(code) or not 1<=n<=999:raise ValueError('input')
    data=json.dumps({'Input_0':dict(market_cd='KRX',iem_cd=code,array_cnt=str(n),view_main_yn='Y')}).encode()
    if not hasattr(q.local,'history'):
        q.local.history=http.client.HTTPSConnection(nh.HOST,8443,timeout=20,context=nh.TLS)
    c=q.local.history
    for retry in range(3):
        headers={'Authorization':'Bearer '+q.slot(),'Content-Type':'application/json; charset=UTF-8'}
        if continuation:headers.update(continuation)
        try:
            c.request('POST',nh.PREFIX+'currentDaily',body=data,headers=headers)
            r=c.getresponse();raw=r.read(2000001)
            if len(raw)>2000000:raise nh.Unavailable('RESPONSE_SIZE')
            if r.status==200:
                obj=json.loads(raw.decode('utf-8-sig'))
                rows=obj.get('Output_0')
                token=r.getheader('cts','').strip()
                flag=r.getheader('cts_flag','').strip().upper()
                more=flag=='Y' or (not flag and str(obj.get('rsp_cd','')).strip() in MORE)
                cursor=None
                if more and token and len(token)<=4096 and token.isascii() and token.isprintable():
                    cursor={'cts':token}
                    if flag:cursor['cts_flag']=flag
                return (rows if isinstance(rows,list) else []),cursor,('more' if cursor else 'no_key' if more else 'end')
            if r.status!=429 and r.status<500:return [],None,'rejected'
        except (OSError,http.client.HTTPException):
            c.close()
        time.sleep(2**retry)
    return [],None,'unavailable'

def parse(rows,cutoff):
    data={}
    for r in rows:
        if not isinstance(r,dict):continue
        day=nh.trading_date(r.get('bsop_date',''))
        if not day or day>cutoff:continue
        try:vol=nh_stage.number(r.get('acml_vol',''))
        except ValueError:vol=-1
        value=nh_pair.daily_strength(r,vol) if vol>=0 else {'status':'invalid'}
        if day in data and data[day]!=value:value={'status':'conflict'}
        data[day]=value
    return data

def history(q,code,n,cutoff,limit=1):
    data={};seen=set();cursor=None
    for page in range(1,limit+1):
        rows,cursor,state=request(q,code,n,cursor)
        block=parse(rows,cutoff)
        fresh=len(block.keys()-data.keys())
        for k,val in block.items():
            if k in data and val!=data[k]:data[k]={'status':'conflict'}
            else:data[k]=val
        if not cursor:break
        if cursor['cts'] in seen or not fresh:
            state='repeat'
            break
        seen.add(cursor['cts'])
    return data,page,state

def report(tag,values):
    dates=set();obs=set();sets=[];counts=Counter()
    for data in values:
        dates.update(data)
        valid={d for d,v in data.items() if v['status']=='observed'}
        obs.update(valid);sets.append(valid)
        counts.update(v['status'] for v in data.values())
    common=set.intersection(*sets) if sets else set()
    print(tag,'stocks',len(values),'bars',len(dates),'oldest_bar',min(dates,default='-'),
          'strength_days',len(obs),'oldest_positive',min(obs,default='-'),'last_positive',max(obs,default='-'),
          'common_days',len(common),'common_start',min(common,default='-'),'status',dict(counts),flush=True)
    return len(obs)

def probe():
    through=posting.target(dt.datetime.now(nh.KST))
    items=nh.roster()
    codes=[k for k in ['005930','000660','005380','035900','041510','036930'] if k in items and not items[k][2]]
    if len(codes)<2:raise ValueError('sample')
    q=nh.Quotes();first=nh.sample_codes(items)
    scores=[]
    for n in (20,60,100,300,600,999):
        data=[history(q,c,n,through) for c in first]
        sets=[v for v,_,_ in data]
        days=report('WINDOW_'+str(n),sets)
        print('WINDOW_CHECK',n,dict(Counter(st for _,_,st in data)),flush=True)
        scores.append((days,min(map(len,sets)),-n))
    count=-max(scores)[2]
    values=[history(q,c,count,through,limit=64) for c in codes]
    print('WINDOW_FINAL','through',through,'request',count,'pages',sum(k for _,k,_ in values),
          'states',dict(Counter(s for _,_,s in values)),flush=True)
    days=report('WINDOW_OBSERVED',[a for a,_,_ in values])
    print('WINDOW_CHECKED','calls',q.count,'distinct_values',
          sum(len({v['value'] for v in a.values() if v['status']=='observed'})>1 for a,_,_ in values),flush=True)
    if not days:raise ValueError('no strength')
if __name__=='__main__':
    try:probe()
    except Exception as exc:
        print('WINDOW_FAILED',type(exc).__name__,flush=True)
        sys.exit(1)
