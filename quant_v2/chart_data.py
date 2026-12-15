"""Only encrypted chart data leaves the runner. Never receives the user's holdings."""
import base64, csv, hashlib, io, json, os, sys, traceback
from functools import partial
from pathlib import Path
import numpy as np
import b_publish as publisher
import b_web as b
import swing_scores as scores
import investor_input
import nh_sync

VERSION='engistock.chart.2'
SIZE=5500000
AAD=b'EngiStock/Chart/1'
WINDOW=60

def flows(store,key,days):
    out={d:{} for d in days}
    def load(raw,expected=None):
        reader=csv.reader(io.TextIOWrapper(io.BytesIO(raw),encoding='utf8'))
        if expected and next(reader)!=['ticker','date',*investor_input.FIELDS]:
            raise ValueError('flow schema')
        for code,d,vol,foreign,inst,_ in reader:
            if expected and d!=expected: raise ValueError('session')
            if d in out and int(vol)>0:
                out[d][code]=[int(foreign),int(inst)]
    if days[0]<=investor_input.END:
        raw=store.read(investor_input.LABEL,key)
        if raw: load(raw['rows.csv'])
    for d in days:
        if d>=nh_sync.START:
            raw=store.read(nh_sync.LABEL+d,key)
            if raw: load(raw['flow.csv'],d)
    return out

def series(frames,k,flow,points,ranks,allow):
    # Stop at missing observations and price-basis changes. Never draw across splits.
    last=frames[-1][0][1][k]
    code=k[1].decode()
    closes=[];bars=[]
    for f,_ in reversed(frames):
        d=f[0];p=f[1].get(k)
        if not p or p[0]!=last[0] or abs((p[5]/p[1])/(last[5]/last[1])-1)>1e-6:break
        if len(bars)<WINDOW:
            bars.append([p[5],*p[6:10],*flow[d].get(code,[None,None]),points[d].get(k),ranks[d].get(k,p[10]),allow[d]])
        else:
            closes.append(p[8])
    return [closes[::-1],bars[::-1]]

def build(store,key,date):
    frames,sources,names=b.latest_frames(store,key,WINDOW+119,reader=partial(b.data.frame,bars=True))
    days=[f[0] for f,_ in frames[-WINDOW:]]
    if days[-1]!=date:raise ValueError('chart clock')
    flow=flows(store,key,days)
    ref=scores.baseline(store,key)
    models={};points={};ranks={};allow={}
    for (day,px,keys,x,_),_ in frames[-WINDOW:]:
        y=day[:4]
        if y not in models:
            prior=[names[s] for s in sources if s.split('_')[1][:4]<y]
            models[y]=b.weights_for(store,key,y,hashlib.sha256(b.encode(prior)).hexdigest())
        m=scores.regime(x)
        raw=b.design(x)@models[y]
        buckets=np.searchsorted(ref['edges'],raw)
        ranks[day]={keys[i]:j+1 for j,i in enumerate(np.lexsort((-x[:,44],-raw)))}
        allow[day]=int(m>=3)
        points[day]={k:z[0] for k,i in zip(keys,buckets) if (z:=ref['stats'].get(f'{m}-{i}'))}
    stocks={k[1].decode():series(frames,k,flow,points,ranks,allow) for k,p in px.items() if p}
    print('CHART_READY',date,len(stocks),len(days),len(flow[date]),flush=True)
    return dict(date=date,days=days,stocks=stocks)

def main():
    if not publisher.CHART: raise ValueError('mode')
    swing=json.loads(Path(os.environ['SWING_OUTPUT']).read_bytes())
    public=b.serialization.load_pem_public_key((b.ROOT/'b_web_public.pem').read_bytes())
    fp=hashlib.sha256(public.public_bytes(b.serialization.Encoding.DER,b.serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()
    if fp!=swing['recipient']:raise ValueError('recipient')
    date=swing['date']
    current=publisher.api()
    if current:
        old=publisher.validate(base64.b64decode(current['content']))
        if old['date']==date and old['recipient']==fp and old['version']==VERSION:
            print('CHART_CURRENT',date)
            return
    obj=build(b.Draft(),os.environ['KRX_TOKEN'].strip(),date)
    packet=scores.seal(obj,public,size=SIZE,aad=AAD)
    Path(os.environ['B_OUTPUT']).write_bytes(b.encode(dict(version=VERSION,date=date,recipient=fp,packet=packet)))

if __name__=='__main__':
    try: main()
    except Exception as e:
        print('CHART_FAILED',type(e).__name__,[f.lineno for f in traceback.extract_tb(e.__traceback__)])
        sys.exit(1)
