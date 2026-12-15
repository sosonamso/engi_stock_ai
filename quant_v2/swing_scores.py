"""Fixed historical cohorts for Model B. Only the existing public recipient can open the result."""
from collections import deque
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import b_web as b
from swing_sim import tax

CACHE='swing_cohort_2019_25_v1'
VERSION='engistock.swing.1'
SIZE=700000
AAD=b'EngiStock/Swing/1'


def regime(x):
    a,m=(x[:,[20,21]]>0).mean(axis=0)
    return int(a>=.5)*3+(0 if m<=.35 else 2 if m>=.65 else 1)


def realized(q):
    # Independent next-open trades. Gaps and broken observations never become wins.
    d,px,keys,x,_=q[0]
    path=np.full((len(keys),20,4),np.nan)
    for t in range(20):
        quotes=q[t+1][1]
        for i,k in enumerate(keys):
            v=quotes.get(k)
            if v and v[0]==px[k][0]:
                path[i,t]=v[1:5]
    base=path[:,0,0].copy()
    live=(base>0)&(base<=1.28*np.array([px[k][2] for k in keys]))
    path/=base[:,None,None]
    stop=1-np.clip(2*x[:,32],.04,.12)
    net=np.full(len(keys),np.nan)
    pending=np.zeros(len(keys),bool)
    for t in range(20):
        o,c,h,l=path[:,t].T
        live &= np.isfinite(c)
        locked=(h==l)&(h<.72*(path[:,t-1,1] if t else 1))
        fill=np.where(pending|(o>=1.15),o,np.where(h>=1.15,1.15,c))
        sell=live&~locked&(pending|(h>=1.15)|(t==19))
        net[sell]=fill[sell]*(1-.0005)*(1-.00015-tax(q[t+1][0]))/((1+.0005)*(1+.00015))-1
        live &= ~sell
        pending |= c<=stop
    return net


def points(mean):
    return min(100,max(0,round(50+1000*mean)))


def build(rows,cutoff='20260101',*,detail=False):
    # No post-2025 outcomes in thresholds, means, or breadth groups.
    train=[r for r in rows if r[1]<cutoff]
    edges=np.quantile(np.concatenate([r[3] for r in train]),[.10,.25,.5,.75,.9,.95,.98,.99,.995,.999])
    groups={}
    for day,end,m,raw,net in train:
        buckets=np.searchsorted(edges,raw)
        for k in np.unique(buckets):
            arr=net[buckets==k]
            good=arr[np.isfinite(arr)]
            record=groups.setdefault(f'{m}-{k}',np.zeros(5))
            record += [len(good),int(len(good)>0),good.sum(),(good>0).sum(),len(arr)-len(good)]
    stats={}
    for key,(n,days,total,wins,excluded) in groups.items():
        if n>=100 and days>=40:
            stats[key]=[points(total/n),round(total/n*100,3),round(100*wins/n,1),int(n),int(days),int(excluded)]
    results={}
    for d,end,m,raw,net in rows:
        if d<'20260101' or end>'20261211':
            continue
        idx=np.searchsorted(edges,raw)
        for k in np.unique(idx):
            a=stats.get(f'{m}-{k}')
            if not a:continue
            valid=(idx==k)&np.isfinite(net)
            band='under50' if a[0]<50 else '50to59' if a[0]<60 else '60plus'
            for setname,mask in [('all',valid),('top10',valid&(np.argsort(np.argsort(-raw))<10))]:
                v=net[mask]
                if not len(v):continue
                z=results.setdefault(setname+'_'+band,np.zeros(4))
                z += [len(v),v.sum(),len(v)*a[1],(v>0).sum()]
    checks={k:[int(n),round(exp/n,3),round(100*s/n,3),round(100*win/n,1)] for k,(n,s,exp,win) in results.items()}
    print('SWING_CHECK',len(train),len(stats),json.dumps(checks),flush=True)
    result=dict(edges=edges.tolist(),stats=stats,checks=checks)
    if detail:result['counts']={k:(r[0],r[1]) for k,r in groups.items()}
    return result


def baseline(store,key):
    cache=store.read(CACHE,key)
    if cache:
        return json.loads(cache['cohorts.json'])
    q=deque(maxlen=21)
    gram=np.zeros((250,250));rhs=np.zeros(250)
    rows=[]
    weights={}
    for frame,_ in b.rank_ic.stream(store,key,reader=b.data.frame):
        day=frame[0]
        if day>'20261211':break
        if day<'20140101':continue
        yr=day[:4]
        if yr>='2019' and yr not in weights:
            weights[yr]=np.linalg.solve(gram+np.eye(250)*(.03*np.trace(gram)/250),rhs)
        q.append(frame)
        if len(q)<21:continue
        start=q[0][0]
        x=b.design(q[0][3])
        if start>='20190101':
            rows.append((start,day,regime(q[0][3]),x@weights[start[:4]],realized(q)))
        if yr<'2026':
            keep,y=b.outcomes(q)
            if keep.sum()>=100:
                a=x[keep];a-=a.mean(0)
                gram+=a.T@a/len(a)
                rhs+=a.T@(y[keep]-y[keep].mean())/len(a)
    if len(rows)<1900 or rows[-1][1]!='20261211':raise ValueError('incomplete')
    ref=build(rows)
    store.write(CACHE,key,{'cohorts.json':b.encode(ref)})
    return ref


def create(store,key):
    report=b.compute(store,key,b.collect.today())
    if not report:raise ValueError('stale')
    latest=report['days'][-1]
    ref=baseline(store,key)
    frames,sources,names=b.latest_frames(store,key,22)
    if latest['date']!=frames[-1][0][0]:raise ValueError('clock')
    model={}
    stocks={}
    for frame,_ in frames[-2:]:
        day,px,keys,x,_=frame
        year=day[:4]
        if year not in model:
            prior=[names[s] for s in sources if s.split('_')[1][:4]<year]
            model[year]=b.weights_for(store,key,year,hashlib.sha256(b.encode(prior)).hexdigest())
        raw=b.design(x)@model[year]
        order=np.lexsort((-x[:,44],-raw))
        bucket=np.searchsorted(ref['edges'],raw)
        m=regime(x)
        scored={keys[i]:[n+1,ref['stats'].get(f'{m}-{bucket[i]}'),round(float(np.clip(2*x[i,32],.04,.12)),7)] for n,i in enumerate(order)}
        if frame is frames[-2][0]:
            prev=scored
    for k,v in px.items():
        if not v:continue
        code=k[1].decode('ascii')
        close=round(v[2]*v[5]/v[1])
        # Only include continuous, same-basis closes. Never compare split prices to unadjusted costs.
        closes=[]
        for f,_ in reversed(frames):
            p=f[1].get(k)
            if not p or p[0]!=v[0] or abs((p[5]/p[1])/(v[5]/v[1])-1)>1e-6:break
            closes.append(round(p[2]*p[5]/p[1]))
        stocks[code]=[close,scored.get(k),prev.get(k),closes]
    for i,s in enumerate(latest['stocks']):
        record=stocks[s['code']]
        if record[0]!=s['close'] or record[1][0]!=i+1:
            raise ValueError('rank parity')
    result=dict(date=day,generated=report['generated'],latest=latest,dates=[f[0] for f,_ in frames],
                breadth=[round(100*d['above']/d['total'],2) for d in report['days'][-20:]],
                stocks=stocks,checks=ref['checks'])
    print('SWING_READY',day,len(stocks),len(scored),flush=True)
    return result


def seal(obj,public,*,size=SIZE,aad=AAD):
    body=gzip.compress(b.encode(obj),mtime=0)
    if len(body)>size-4:raise ValueError('payload')
    aes=b.AESGCM.generate_key(bit_length=256)
    wrapped=public.encrypt(aes,b.padding.OAEP(mgf=b.padding.MGF1(b.hashes.SHA256()),algorithm=b.hashes.SHA256(),label=None))
    iv=os.urandom(12)
    padded=(len(body).to_bytes(4,'big')+body).ljust(size,b'\0')
    encrypted=b.AESGCM(aes).encrypt(iv,padded,aad)
    return base64.b64encode(wrapped+iv+encrypted).decode('ascii')


def main():
    obj=create(b.Draft(),os.environ['KRX_TOKEN'].strip())
    public=b.serialization.load_pem_public_key((b.ROOT/'b_web_public.pem').read_bytes())
    fingerprint=hashlib.sha256(public.public_bytes(b.serialization.Encoding.DER,b.serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()
    raw=b.encode(dict(version=VERSION,date=obj['date'],recipient=fingerprint,packet=seal(obj,public)))
    Path(os.environ['SWING_OUTPUT']).write_bytes(raw)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        print('SWING_FAILED',type(e).__name__,[f.lineno for f in traceback.extract_tb(e.__traceback__)])
        sys.exit(1)
