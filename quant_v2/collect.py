"""EngiStock KR. Local research database, no orders, no telemetry."""
import argparse, csv, datetime as dt, getpass, html, json, os, sqlite3, subprocess
import time, urllib.error, urllib.request, re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
KST=dt.timezone(dt.timedelta(hours=9))
MARKETS={'KOSPI':'stk_bydd_trd','KOSDAQ':'ksq_bydd_trd'}
CLOSED=set((ROOT/'closed.txt').read_text().split())
FIELDS='TDD_OPNPRC TDD_HGPRC TDD_LWPRC TDD_CLSPRC ACC_TRDVOL ACC_TRDVAL MKTCAP LIST_SHRS'.split()
def today():
    return dt.datetime.now(KST)
def dates(start,end):
    d=dt.datetime.strptime(end,'%Y%m%d').date()
    while d.strftime('%Y%m%d')>=start:
        if d.weekday()<5: yield d.strftime('%Y%m%d')
        d-=dt.timedelta(days=1)
def init(folder):
    folder.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(folder/'krx.sqlite',timeout=10)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS prices(date TEXT,market TEXT,ticker TEXT,name TEXT,open INTEGER,high INTEGER,low INTEGER,close INTEGER,volume INTEGER,value_krw INTEGER,market_cap INTEGER,shares INTEGER,flag TEXT,PRIMARY KEY(date,market,ticker)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS progress(date TEXT,market TEXT,status TEXT,n INTEGER,flags INTEGER,checked TEXT,tries INTEGER,PRIMARY KEY(date,market));
    CREATE TABLE IF NOT EXISTS calls(day TEXT PRIMARY KEY,n INTEGER);
    CREATE VIEW IF NOT EXISTS daily_price AS SELECT * FROM prices;
    """)
    return db
def keywin(raw=None):
    # User-scoped Windows DPAPI through built-in Windows PowerShell. No key in argv.
    path=Path(os.environ['LOCALAPPDATA'])/'EngiStockKR'/'key.dpapi'
    path.parent.mkdir(exist_ok=True)
    if raw is None and not path.exists(): return ''
    cmd="$ErrorActionPreference='Stop';Add-Type -AssemblyName System.Security;"
    if raw is None:
        cmd+="[Console]::Write([Text.Encoding]::UTF8.GetString([Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes($env:ENGI_PATH),$null,'CurrentUser')))"
    else:
        cmd+="[IO.File]::WriteAllBytes($env:ENGI_PATH,[Security.Cryptography.ProtectedData]::Protect([Text.Encoding]::UTF8.GetBytes([Console]::ReadLine()),$null,'CurrentUser'))"
    r=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',cmd],env={**os.environ,'ENGI_PATH':str(path)},input=(raw or '')+'\n',text=True,capture_output=True,timeout=15)
    return r.stdout.strip() if not r.returncode else ''
class Stop(Exception): pass
class Auth(Stop): pass
class Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args): return None
def decode(body):
    ob=json.loads(body.decode('utf-8-sig'))
    if not isinstance(ob,dict): raise Stop('응답 형식 확인 필요')
    if str(ob.get('respCode')) in ('401','403'): raise Auth('인증키 또는 서비스 승인 확인 필요')
    rows=ob.get('OutBlock_1')
    if not isinstance(rows,list): raise Stop('API 응답 오류. 이용 한도 또는 서비스 상태 확인 필요')
    return rows
def fetch(db,key,d,m):
    url='https://data-dbg.krx.co.kr/svc/apis/sto/'+MARKETS[m]+'?basDd='+d
    for attempt in range(3):
        time.sleep(0.45+attempt*3)
        day=today().strftime('%Y%m%d')
        with db:
            db.execute('INSERT OR IGNORE INTO calls VALUES (?,0)',(day,))
            if not db.execute('UPDATE calls SET n=n+1 WHERE day=? AND n<9000',(day,)).rowcount:
                raise Stop('이 PC의 오늘 요청 9,000회 도달. 내일 다시 시작하세요.')
        try:
            req=urllib.request.Request(url,headers={'AUTH_KEY':key,'Accept':'application/json'})
            with urllib.request.build_opener(Direct()).open(req,timeout=35) as r:
                return decode(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (401,403):raise Auth('인증키·기간·두 서비스 승인 확인 필요')
            if e.code<500:raise Stop('KRX HTTP '+str(e.code)+' / 인증·한도 확인')
        except (OSError,ValueError): pass
    raise Stop('네트워크 또는 KRX 응답 오류 3회. 다시 실행하면 이어받습니다.')
def number(v):
    a=str(v).replace(',','').strip()
    if a in ('','-','None','null'):return None
    return int(a)
def parse(d,m,rows):
    out=[]; codes=set()
    for r in rows:
        if not isinstance(r,dict) or str(r.get('BAS_DD','')).replace('/','').replace('-','')!=d:
            raise ValueError('date')
        code=str(r['ISU_CD']).strip()
        if not re.fullmatch('[A-Za-z0-9]{6}',code) or code in codes:raise ValueError('ticker')
        codes.add(code)
        o,h,l,c,v,a,cap,sh=[number(r.get(f)) for f in FIELDS]
        # Only Namuh records with two matching dated closes may omit turnover.
        unpriced=(a is None and r.get('NH_TURNOVER_STATUS')=='UNVERIFIED'
                  and r.get('NH_PERIOD_CLOSE')==c and isinstance(r.get('NH_REPORTED_AMOUNT'),int)
                  and r['NH_REPORTED_AMOUNT']>=0)
        if not v:flag='NO_VOLUME'
        elif (None in (o,h,l,c) or min(o,h,l,c,v)<=0 or not l<=min(o,c)<=max(o,c)<=h
              or (not unpriced and (a is None or a<=0))): flag='CHECK'
        else:flag=''
        out.append((d,m,code,r['ISU_NM'],o,h,l,c,v,a,cap,sh,flag))
    return out
def save(db,d,m,rows,stamp):
    records=parse(d,m,rows)
    n=len(records);flags=sum(bool(x[-1]) for x in records)
    if n and (n<300 or flags>n*0.5):raise ValueError('incomplete')
    state='OK' if n else ('CLOSED' if d in CLOSED else 'EMPTY')
    with db:
        if n:
            db.execute('DELETE FROM prices WHERE date=? AND market=?',(d,m))
            db.executemany('INSERT INTO prices VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',records)
        db.execute('INSERT INTO progress VALUES(?,?,?,?,?,?,1) ON CONFLICT(date,market) DO UPDATE SET status=excluded.status,n=excluded.n,flags=excluded.flags,checked=excluded.checked,tries=tries+1',(d,m,state,n,flags,stamp))
    return state
def plans(db,start,end,stamp):
    state={(d,m):(s,t) for d,m,s,t in db.execute('SELECT date,market,status,checked FROM progress')}
    for d in dates(start,end):
        for m in MARKETS:
            s,t=state.get((d,m),('',None))
            if s=='OK' or (s=='CLOSED' and not any(state.get((d,k),('',))[0]=='OK' for k in MARKETS)):continue
            yield d,m
def report(db,folder,start,end,msg):
    p={(d,m):(s,n,f) for d,m,s,n,f in db.execute('SELECT date,market,status,n,flags FROM progress WHERE date BETWEEN ? AND ?',(start,end))}
    lines=[];stats={};detail=[]
    for d in dates(start,end):
        for m in MARKETS:
            s,n,f=p.get((d,m),('TODO',0,0))
            if not n and any(p.get((d,k),('',))[0]=='OK' for k in MARKETS) and s!='TODO':s='GAP'
            z=stats.setdefault((d[:4],m),[0]*6)
            z[0]+=s=='OK';z[1]+=n;z[2]+=f;z[3]+=s=='CLOSED';z[4]+=s in ('EMPTY','GAP');z[5]+=s=='TODO'
            lines.append([d,m,s,n,f])
            if s in ('EMPTY','GAP'):detail.append(d+' '+m+' '+s)
    with (folder/'coverage.csv').open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.writer(file);w.writerow(['date','market','status','rows','flags']);w.writerows(lines)
    body=''.join('<tr><td>'+y+'</td><td>'+m+'</td>'+''.join('<td>'+format(a,',')+'</td>' for a in v)+'</tr>' for (y,m),v in stats.items())
    totals=[sum(v[i] for v in stats.values()) for i in range(6)]
    page="""<!doctype html><meta charset="utf-8"><title>EngiStock KR</title>
    <style>body{font:16px/1.6 'Malgun Gothic',sans-serif;background:#f3f7fa;color:#153047;max-width:1040px;margin:4% auto;padding:16px}b{color:#087875}h1{font-size:28px}section{padding:20px;background:white;border-radius:12px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;text-align:right}th{background:#16384e;color:white}tr:nth-child(even){background:#e7f2f2}a{color:#087875}</style>
    <b>ENGISTOCK &nbsp; / &nbsp; KOREA</b><h1>국내 주식 일봉 수집 현황</h1>"""
    page+=f'<section>{start} — {end}　{html.escape(msg)}<h2>{totals[1]:,}행　·　확인 필요 {totals[4]:,}건　·　미수집 {totals[5]:,}건</h2>출처 한국거래소 KRX OPEN API　 <a href="coverage.csv">날짜별 점검표</a><p>두 시장을 개별 집계합니다. 표시 행은 거래량 0, 결측 또는 가격 이상 등 검토 대상입니다. 원시 가격은 기업행사 조정 전입니다.</p></section>'
    page+='<p>EMPTY는 예상 거래일에 빈 응답, GAP은 한 시장만 수신된 날입니다. 휴장 추정은 별도 달력과 빈 응답이 일치한 경우입니다.</p><p>'+' · '.join(detail[:12])+'</p>'
    page+='<table><tr>'+''.join('<th>'+k+'</th>' for k in ['연도','시장','수집일','전체 행','표시 행','휴장 추정','확인 필요','미수집'])+'</tr>'+body+'</table>'
    (folder/'report.html').write_text(page,encoding='utf8')
def run(db,start,end,update_key=False):
    stamp=today().strftime('%Y%m%d')
    work=list(plans(db,start,end,stamp))
    if not work:return '신규 요청 없음. 다음 실행 시 미확인 날짜를 다시 조회합니다.'
    print(f'{start} ~ {end} / 남은 요청 {len(work):,}건 / Ctrl+C 중단 후 재개 가능')
    key='' if update_key else (os.getenv('KRX_TOKEN') or os.getenv('KRX_AUTH_KEY','')).strip()
    win=os.name=='nt'
    if not key and win and not update_key:
        try:key=keywin()
        except (OSError,subprocess.TimeoutExpired):pass
    fresh=not key
    if fresh:
        key=getpass.getpass('KRX 인증키를 붙여넣고 Enter (화면에 표시되지 않음) > ').strip()
    if not key or not key.isascii() or not key.isprintable() or ' ' in key:raise Stop('키 입력을 확인하세요.')
    empty=0
    for i,(d,m) in enumerate(work,1):
        if i<5 or i%25==0:print(f'{i:,}/{len(work):,}  {d} {m}',flush=True)
        try:rows=fetch(db,key,d,m)
        except Auth as ex:raise Auth(m+' '+str(ex)+' / 키와 권한을 확인하세요') from None
        try:s=save(db,d,m,rows,stamp)
        except (KeyError,ValueError,TypeError) as ex:raise Stop(f'{d} {m} 응답 구조·일자·중복·건수 점검 필요. 기존 자료 유지') from None
        if s=='OK':
            empty=0
            if fresh and win and not os.getenv('CI'):
                try:
                    keywin(key)
                    if keywin()!=key:print('인증키 저장 실패. 이번 실행은 계속합니다.')
                except (OSError,subprocess.TimeoutExpired):print('키 저장 생략')
                fresh=False
        elif s=='EMPTY':
            empty+=1
            if empty>=8:raise Stop('예상 거래일에 빈 응답이 반복되어 중지했습니다. 승인·서비스 확인 후 재시도하세요.')
        if i%250==0:report(db,DATA,start,end,'수집 중')
    return '요청 처리 종료. 확인 필요 건수를 확인하세요.'
def main():
    parser=argparse.ArgumentParser()
    now=today()
    parser.add_argument('--start',default='20100104')
    from posting import target
    parser.add_argument('--end',default=target(now))
    parser.add_argument('--reset',action='store_true')
    a=parser.parse_args()
    if not ('20100104'<=a.start<=a.end<=now.strftime('%Y%m%d')):raise SystemExit('날짜 범위 오류')
    for date in (a.start,a.end):dt.datetime.strptime(date,'%Y%m%d')
    db=init(DATA)
    if os.name=='nt':
        import msvcrt
        lock=(DATA/'running.lock').open('a+b')
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise SystemExit('이미 실행 중입니다.')
    try:
        if a.reset and os.name=='nt':
            (Path(os.environ['LOCALAPPDATA'])/'EngiStockKR'/'key.dpapi').unlink(missing_ok=True)
        msg=run(db,a.start,a.end,a.reset)
    except KeyboardInterrupt:msg='사용자가 중단했습니다. 다시 시작하면 이어받습니다.'
    except Stop as ex:msg=str(ex)
    except Exception as ex:msg='오류 '+type(ex).__name__+' / 디스크 공간·파일 잠금·인터넷 연결을 확인하세요.'
    print(msg)
    try:report(db,DATA,a.start,a.end,msg)
    finally:db.close()
if __name__=='__main__':main()
