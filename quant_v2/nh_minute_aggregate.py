"""Read-only in-run computation. Seal anonymous summary tables only, never individual records."""
import base64, concurrent.futures, gzip, hashlib, json, os, pathlib, re, sys, time
from urllib.request import build_opener, Request, HTTPRedirectHandler
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from nh_minute_window import nh, minute
ROOT='https://api.github.com/repos/sosonamso/engi_stock_research/contents/minute_study/'
REF='7ab04a548f61760a07aa242c0332af9d82ff25ff'
FILES={'analyze.py': 'cbf17612ecfa7fe13514417ce3e5c94b7ce7124aade066ea29b2b429a9ba5a72', 'bench.py': 'fb93fc4b719f8fff9fde49764a4abd48bb757658f5c90fb9cb327d5fe0d88daf', 'follow.py': 'f719b89f788fcfdeccfacf478ae1ca6a41ef239dcff7bcc32006ab4b030fc255', 'industry.json': 'd290e5f37811841b02f5eb6d3a522659daabfd4b246977a937b2b28d25bfdd32', 'minutes.py': '7b02347e2b26f812dc72c0e2440e47bf0df8e0e8f81616a040f69a71ced35763', 'pxstats.py': '9169da27f124e3bf9c881b38615574e1e6edc20bb53a4dab76a9c1104789818b', 'quality.py': '4c9c256c9863f722b3fb8d68069cd7c6016cca2ad853e906725f2b0f27f06858', 'sampling.txt': '13f1da19eef8a12567b3c8d5827b3aa50704c6ccdc54b4c93aeae3d0684d32ba', 'stats.py': '38c03adc65ef8f1a5631b7e8772e9d398486508d4a6974c57edefffb879d1257'}
PIN='13f1da19eef8a12567b3c8d5827b3aa50704c6ccdc54b4c93aeae3d0684d32ba'
M='bsop_time stck_oprc stck_hgpr stck_lwpr stck_prpr vol tr_pbmn'.split()
F='bsop_hour stck_prpr cntg_vol shnu_cntg_smtn seln_cntg_smtn stnr_cntg_smtn cttr acml_vol'.split()
KEY=b"""-----BEGIN PUBLIC KEY-----
MIIBojANBgkqhkiG9w0BAQEFAAOCAY8AMIIBigKCAYEAq6RZmoMQNr7nxK9ylq2h
qHu8uTgXdEndq9RDZTy7fwDX0qP/JlfgqdUijBSrmTsXpRuhS6QL4cdqpcOlQ4Et
N5YjxXo+208nMyNOSAgD3A8hQBTDw5xcOhNxzD+d+qergD+wBZ3us0NvUbiXHGhd
og6hW1nt600grxaAk94bPxHKu86gF67KsgO+0YUe6K7cOV1e3tgwKSt0+m89EUjs
G4jy3Ai9w3qbgUgnqxiUShOkQGz91z/Nb2EN5hhAzfrN+1dxCwt1rTx0ZHg3iHD+
WmHAjaVIgSeiKUidSwLzbj4wPJAVKyHIGG5w7gQauKRmBTc4QmS2C7+H96Tmp4Dv
6M+MZvwC81v0/ONGsbeDyHdPXmBXMNsAJdaam4lEo6em/naiXZSXyshGFTOIRw7P
htRhvHNPK+gQNhhsGm0MGBO/B0giRDMdzCCq0ZFb9CAztFquqCIBIxMdC+9U7U7E
ZCsrhTPqHG0hZv7vx1iIn+kjiDZn/vql8brOKuKBNQTHAgMBAAE=
-----END PUBLIC KEY-----
"""
class Direct(HTTPRedirectHandler):
    def redirect_request(self,*a,**k):raise ValueError('redirect')
def plan(data):
    if hashlib.sha256(data).hexdigest()!=PIN:raise ValueError('source')
    entries=json.loads(gzip.decompress(base64.b64decode(data,validate=True)))
    if not 1<=len(entries)<=2300:raise ValueError('scope')
    for c,n,dates in entries:
        if not nh.CODE.fullmatch(c) or not 1<=n<=1800 or not 1<=len(dates)<=4 or not all(20261118<=d<=20261230 for d in dates):raise ValueError('request')
    return entries
def prepare(folder):
    folder.mkdir(mode=0o700)
    for name,pin in FILES.items():
        req=Request(ROOT+name+'?ref='+REF,headers={'Authorization':'Bearer '+os.environ['ENGI_RESEARCH_TOKEN'],'Accept':'application/vnd.github.raw+json'})
        with build_opener(Direct()).open(req,timeout=30) as r:data=r.read(60000)
        if hashlib.sha256(data).hexdigest()!=pin:raise ValueError('pin')
        (folder/name).write_bytes(data)
    plan((folder/'sampling.txt').read_bytes())
def reference(folder):
    url='https://raw.githubusercontent.com/FinanceData/marcap/dd521d6ee7f0309b1083960e1549e33e912de99b/data/marcap-2026.parquet'
    with build_opener(Direct()).open(url,timeout=60) as r:data=r.read(95000000)
    if hashlib.sha256(data).hexdigest()!='22307d0acdf7ed96dd7419b381c7412082bf171db43ff0cef416ff36eb45d87a':raise ValueError('reference')
    (folder/'market.parquet').write_bytes(data)
def num(x):
    v=str(x).strip().replace(',','')
    if len(v)>30 or not re.fullmatch(r'[+-]?[0-9]+(?:\.[0-9]+)?',v):return None
    return int(v) if '.' not in v else float(v)
def extract(r,names):
    return [num(r.get(k)) for k in names]
def collect(q,task):
    ix,(c,n,days)=task
    out={str(d):[] for d in days}
    try:
        rows,_=minute(q,c,str(days[-1]),1,n)
        for r in rows:
            dt=nh.trading_date(r.get('bsop_date'))
            if dt in out:out[dt].append(extract(r,M))
        return [ix,out]
    except Exception:return [ix,{}]
def typed(r):
    before=extract(r,F)
    after=[]
    for i,k in enumerate(F):
        v=str(r.get(k,'')).strip().replace(' ','').replace('−','-')
        if i==0 and re.fullmatch(r'[0-9]{1,2}:[0-9]{2}:[0-9]{2}(?:[.][0-9]{1,6})?',v):
            v=v.split('.')[0].replace(':','')
        if i==0 and re.fullmatch('[0-9]{9}',v):v=v[:6]
        if i==6 and v.endswith('%'):v=v[:-1]
        z=num(v)
        if i==0 and z is not None:z=int(z)
        after.append(z)
    return after+before+[int(k in r and str(r.get(k,'')).strip()!='') for k in F]
def recent(q,task):
    ix,(c,_,_)=task
    result=[]
    try:
        nxt=None
        for i in range(4):
            rows,nxt=minute(q,c,trades=True,cursor=nxt)
            result.extend(typed(r) for r in rows)
            if not nxt or not rows:break
    except Exception:pass
    return [ix,result]
def encode(data):
    data=gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':')).encode(),compresslevel=5)
    k=AESGCM.generate_key(bit_length=256)
    iv=os.urandom(12)
    pub=serialization.load_pem_public_key(KEY)
    head=pub.encrypt(k,padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
    return head+iv+AESGCM(k).encrypt(iv,data,b'Research/Aggregate/32')

def process(folder):
    # Isolate the quote credentials from both the analysis and the reporting step.
    tasks=list(enumerate(plan((folder/'sampling.txt').read_bytes())))
    tasks=[(i,(c,400,[20261230])) for i,(c,_,days) in tasks if 20261230 in days]
    if len(tasks)!=130:raise ValueError('coverage')
    cache=folder/'cache';cache.mkdir(mode=0o700)
    q=nh.Quotes()
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        def chunk(kind,t,fn,index):
            result=list(pool.map(lambda x:fn(q,x),t))
            payload=gzip.compress(json.dumps(dict(kind=kind,rows=result),separators=(',',':')).encode(),compresslevel=1)
            (cache/('%03d.gz'%index)).write_bytes(payload)
            print('COVERAGE_BATCH',index,len(t),sum(any(i[1].values()) if kind=='m' else bool(i[1]) for i in result),flush=True)
            if index==0 and not any(any(x[1].values()) for x in result):raise ValueError('empty')
        for k in range(0,len(tasks),240):chunk('m',tasks[k:k+240],collect,k//240)
        chunk('t',[t for t in tasks if 20261230 in t[1][2]],recent,100)

def allow(x):
    # Reject identifiers, individual paths, large arrays, timestamps and non-statistical fields.
    if isinstance(x,dict):
        if len(x)>130:raise ValueError('schema')
        for k,v in x.items():
            if k=='rows' and type(v) is int and 0<=v<=2786:continue
            if not re.fullmatch('[a-zA-Z0-9_]{1,42}',str(k)) or re.search('[0-9]{5}',str(k)) or k in ('code','day','name','stock','entry','dates','rows','ticks','volume','bars','symbol','user','price_path','security','industry'):
                raise ValueError('key')
            allow(v)
    elif isinstance(x,(list,tuple)):
        if len(x)>100:raise ValueError('array')
        for y in x:allow(y)
    elif isinstance(x,str):
        if not re.fullmatch('[a-zA-Z_0-9]{1,35}',x) or re.search('[0-9]{5}',x):raise ValueError('string')
    elif x is not None and not (isinstance(x,(int,float)) and -100000<x<100000):raise ValueError('scalar')
def summarize(folder):
    sys.path.insert(0,str(folder));sys.path.append(str(folder/'deps'))
    from quality import calculate
    stats=calculate(folder)
    if not set(stats)<=set('checks audit strength stats minutes base tests'.split()):raise ValueError('sections')
    clean=json.loads(json.dumps(stats,allow_nan=False))
    allow(clean)
    blob=encode(clean)
    if len(blob)>150000:raise ValueError('size')
    out=folder.parent/'anonymous-research.bin'
    with os.fdopen(os.open(out,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'wb') as f:f.write(blob)
    print('AGGREGATE_CHECKED',clean['checks']['n'],clean['checks']['days'])
if __name__=='__main__':
    try:
        folder=pathlib.Path(os.environ['RUNNER_TEMP'])/'minute-study'
        os.umask(0o077)
        {'prepare':prepare,'reference':reference,'collect':process,'aggregate':summarize}[sys.argv[1]](folder)
    except Exception as e:
        print('CHECK_FAILED',type(e).__name__);sys.exit(1)
