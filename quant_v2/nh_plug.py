"""Namuh PLUG transport. Public master and exactly two quote calls, never an account call."""
import datetime as dt
import http.client
import json
import os
import re
import ssl
import threading
import time
from urllib.parse import urlencode

HOST = 'api.nhplug.com'
MASTER = 'www.nhplug.com'
SLOTS = {b'1':'KOSPI', b'4':'KOSDAQ'}
PREFIX = '/krstock/quote/v1/'
KST = dt.timezone(dt.timedelta(hours=9))
DAY = re.compile(r'20[0-9]{6}')
CODE = re.compile(r'[A-Z0-9]{6}')
TLS = ssl.create_default_context()


class Unavailable(Exception):
    """Only constant diagnostic labels may leave the runner."""


def instruments(raw):
    # Official m_new_stock.h. Fail closed on a layout change or a truncated file.
    if not raw or len(raw) % 237:
        raise Unavailable('MASTER_LAYOUT')
    result = {}
    for offset in range(0, len(raw), 237):
        r = raw[offset:offset+237]
        if r[236:] != b'\n':
            raise Unavailable('MASTER_RECORD')
        market = SLOTS.get(r[6:7])
        if not market or (market == 'KOSPI' and r[165:166] in (b'8', b'E')):
            continue
        code = r[:6].decode('ascii',errors='replace').strip()
        if not CODE.fullmatch(code):
            continue
        name = r[7:48].decode('cp949',errors='replace').strip().lstrip('*#').strip()
        if not name or '\ufffd' in name or not name.isprintable() or code in result:
            raise Unavailable('MASTER_IDENTITY')
        result[code] = (market,name,r[161:162]==b'Y')
    return result


def roster():
    conn=http.client.HTTPSConnection(MASTER,timeout=35,context=TLS)
    try:
        conn.request('GET','/instruments/m_new_stock.mst',headers={'Accept':'*/*'})
        r=conn.getresponse()
        if r.status!=200:
            raise Unavailable('MASTER_HTTP')
        raw=r.read(5000001)
        if len(raw)>5000000:
            raise Unavailable('MASTER_SIZE')
    finally:
        conn.close()
    items=instruments(raw)
    counts=[sum(v[0]==m for v in items.values()) for m in SLOTS.values()]
    print('NH_MASTER',*counts,'halted',sum(v[2] for v in items.values()),flush=True)
    if min(counts)<300:
        raise Unavailable('MASTER_SHORT')
    return items


def request(conn, path, data, headers):
    # Direct TLS only. No redirects, traceback, response dumps or token cache on disk.
    conn.request('POST',path,body=data,headers=headers)
    r=conn.getresponse()
    raw=r.read(2000001)
    if len(raw)>2000000:
        raise Unavailable('RESPONSE_SIZE')
    if r.status!=200:
        return r.status, {}
    try:
        obj=json.loads(raw.decode('utf-8-sig'))
    except (ValueError,UnicodeError):
        raise Unavailable('JSON') from None
    if not isinstance(obj,dict):
        raise Unavailable('ENVELOPE')
    return 200,obj


def session(key, secret):
    if not key or not secret:
        raise Unavailable('NOT_CONFIGURED')
    if not all(x.isascii() and x.isprintable() and ' ' not in x for x in (key,secret)):
        raise Unavailable('CREDENTIAL_FORMAT')
    # PLUG requires the grant fields in the query of this fixed HTTPS POST.
    # Never log request paths, bodies, tokens, response messages or exceptions.
    conn=http.client.HTTPSConnection(HOST,8443,timeout=15,context=TLS)
    try:
        params=urlencode(dict(appkey=key,appsecretkey=secret,grant_type='client_credentials',scope='oob'))
        status,auth=request(conn,'/oauth2/token?'+params,b'',
                            {'Content-Type':'application/x-www-form-urlencoded'})
    finally:
        conn.close()
    if status!=200:
        raise Unavailable('AUTH_HTTP_'+str(status))
    token=auth.get('access_token')
    if not isinstance(token,str) or not token or not token.isascii() or not token.isprintable():
        raise Unavailable('AUTH_REJECTED')
    return token


class Quotes:
    def __init__(self):
        self.key=os.environ.pop('NHPLUG_APP_KEY','').strip()
        self.secret=os.environ.pop('NHPLUG_APP_SECRET','').strip()
        self.token=session(self.key,self.secret)
        self.local=threading.local()
        self.lock=threading.Lock()
        self.last=time.monotonic()
        self.started=self.last
        self.count=0
        self.renewed=False
        self.cancel=threading.Event()
        print('NH_AUTH_OK',flush=True)

    def slot(self):
        with self.lock:
            if self.cancel.is_set() or time.monotonic()-self.started > 2700:
                raise Unavailable('TIME_LIMIT')
            time.sleep(max(0,self.last+.27-time.monotonic()))
            self.last=time.monotonic()
            self.count+=1
            return self.token

    def fetch(self, code, method='period', count=6):
        if method not in ('currentDaily','period') or not CODE.fullmatch(code) or not 1<=count<=60:
            raise Unavailable('INPUT')
        body=dict(market_cd='KRX',iem_cd=code,array_cnt=str(count),view_main_yn='Y')
        if method=='period':
            body.update(gubun='1',fake_tick='0',out1_scale_change='0',out2_scale_change='0')
        payload=json.dumps(dict(Input_0=body)).encode()
        if not hasattr(self.local,'conn'):
            self.local.conn=http.client.HTTPSConnection(HOST,8443,timeout=15,context=TLS)
        conn=self.local.conn
        for attempt in range(3):
            token=self.slot()
            try:
                status,obj=request(conn,PREFIX+method,payload,
                    {'Authorization':'Bearer '+token,'Content-Type':'application/json; charset=UTF-8'})
            except (OSError,http.client.HTTPException):
                conn.close()
                status=503
            if status==200:
                if 'Output_0' not in obj:
                    raise Unavailable('QUOTE_EMPTY')
                return obj
            if status==401:
                with self.lock:
                    if self.token==token:
                        if self.renewed:
                            raise Unavailable('TOKEN_REJECTED')
                        self.renewed=True
                        self.token=session(self.key,self.secret)
                        self.last=time.monotonic()
                continue
            if status!=429 and status<500:
                raise Unavailable('QUOTE_HTTP_'+str(status))
            time.sleep(2**(attempt+1))
        raise Unavailable('QUOTE_RETRIES')


def sample_codes(items):
    return [next(k for k in (list(hints)+sorted(items)) if k in items and
                 items[k][0]==market and not items[k][2] and k.endswith('0'))
            for market,hints in [('KOSPI',('005930','000660')),('KOSDAQ',('035900','041510'))]]


def diagnostics():
    items=roster()
    if not (os.environ.get("NHPLUG_APP_KEY") and os.environ.get("NHPLUG_APP_SECRET")):
        print("::warning::NH_SETUP_PENDING Add both Namuh credentials in nh-quotes.")
        return
    quotes=Quotes()
    for code in sample_codes(items):
        daily=quotes.fetch(code,'currentDaily').get('Output_0')
        series=quotes.fetch(code)
        rows=series.get('Output_1')
        summary=series.get('Output_0')
        if not daily or not rows or not isinstance(summary,dict):
            raise Unavailable('SAMPLE_DATA')
        recent={str(x['bsop_date']):x for x in daily if DAY.fullmatch(str(x.get('bsop_date','')))}
        matched=[(recent[str(x['bsop_date'])], x) for x in rows if str(x.get('bsop_date')) in recent]
        if not matched:
            raise Unavailable('SAMPLE_DATES')
        same=sum(str(x['stck_clpr']).strip()==str(y['stck_prpr']).strip() for x,y in matched)
        print('NH_REGULAR',items[code][0],'days',len(matched),'close_matches',same,
              'coverage',sum(bool(summary.get(k)) for k in ('lstn_stcn','hts_avls','stck_sdpr')),
              'latest',max(recent),flush=True)
        if same==0 or not summary.get('lstn_stcn'):
            raise Unavailable('SAMPLE_MISMATCH')
    print('NH_PROBE_OK',flush=True)


if __name__=='__main__':
    try:
        diagnostics()
    except Unavailable as exc:
        print('NH_PROBE_STOP',exc.args[0],flush=True)
        raise SystemExit(1)
    except Exception as exc:
        print('NH_PROBE_STOP',type(exc).__name__,flush=True)
        raise SystemExit(1)
