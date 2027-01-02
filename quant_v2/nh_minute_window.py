"""Read-only KRX intraday history diagnostics. No identifiers or quote values in logs."""
import sys, pathlib, http.client, json, re, time
if __name__=='__main__':sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import nh_plug as nh

def minute(q,code,end='',unit=1,count=500,trades=False,cursor=None,omit=False):
    if not nh.CODE.fullmatch(code) or (end and not nh.DAY.fullmatch(end)) or unit not in (1,5,15,30) or not 1<=count<=2000:
        raise ValueError('input')
    body=dict(market_cd='KRX',iem_cd=code,view_main_yn='Y')
    if not trades:
        body.update(xtick=str(unit).zfill(3),today_cls_code='0',gubun='5',array_cnt=str(count),fake_tick='0',out1_scale_change='0',out2_scale_change='0')
        if omit:body.pop('array_cnt')
        if end:body.update(edate=end)
    payload=json.dumps({'Input_0':body}).encode()
    if not hasattr(q.local,'mconn'):
        q.local.mconn=http.client.HTTPSConnection(nh.HOST,8443,timeout=15,context=nh.TLS)
    c=q.local.mconn
    for retry in range(3):
        headers={'Authorization':'Bearer '+q.slot(),'Content-Type':'application/json; charset=UTF-8'}
        if cursor:headers.update({k:v for k,v in cursor.items() if k in ('cts','cts_flag')})
        try:
            c.request('POST',nh.PREFIX+('currentExecution' if trades else 'period'),body=payload,headers=headers)
            r=c.getresponse();raw=r.read(3000001)
            if len(raw)>3000000:raise nh.Unavailable('size')
            if r.status==200:
                obj=json.loads(raw.decode('utf-8-sig'))
                rows=obj.get('Output_0' if trades else 'Output_1')
                cts=r.getheader('cts','').strip()
                flag=r.getheader('cts_flag','').strip().upper()
                cont=None
                if flag!='N' and cts and len(cts)<=4096 and cts.isascii() and cts.isprintable():
                    cont={'cts':cts}
                    if flag=='Y':cont['cts_flag']='Y'
                return (rows if isinstance(rows,list) else []),cont
            if r.status not in (429,500,502,503,504):return [],None
        except (OSError,http.client.HTTPException):
            c.close()
        time.sleep(2**retry)
    return [],None

def check(rows):
    counts={}
    for row in rows:
        day=nh.trading_date(row.get('bsop_date'))
        t=str(row.get('bsop_time','')).strip()
        if day and re.fullmatch(r'[0-9]{3,8}',t):counts.setdefault(day,[]).append(int(t))
    hours=counts[max(counts)] if counts else [0]
    return [len(rows),len(counts),min(counts,default=0),max(counts,default=0),len(hours),min(hours),max(hours),
            sum(all(k in r for k in ('vol','stck_prpr','stck_oprc','stck_lwpr','stck_hgpr')) for r in rows),
            sum('cttr' in r for r in rows)]
def probe():
    items=nh.roster();ids=nh.sample_codes(items);q=nh.Quotes()
    for i,code in enumerate(ids):
        for count in (100,450,999,1800):
            rows,more=minute(q,code,count=count)
            print('RANGE',i,count,*check(rows),int(bool(more)),flush=True)
        for end in ('20261230','20261120','20261020','20260918','20260615','20260105','20250701','20240104','20220602'):
            for unit in ([1,5] if i==0 else [1]):
                rows,more=minute(q,code,end,unit,450)
                print('HISTORY',i,unit,end,*check(rows),int(bool(more)),flush=True)
        rows,more=minute(q,code,trades=True)
        print('TRADE_FIELDS',i,len(rows),sum('cttr' in r for r in rows),sum('bsop_date' in r for r in rows),int(bool(more)))
        rows,more=minute(q,code,count=999)
        for j in range(4):
            if not more:break
            rows,more=minute(q,code,count=999,cursor=more)
            print('PAGED',i,j,*check(rows),int(bool(more)),flush=True)
    print('COMPLETE',q.count)
if __name__=='__main__':
    try:probe()
    except Exception as e:
        print('CHECK_FAILED',type(e).__name__);sys.exit(1)
