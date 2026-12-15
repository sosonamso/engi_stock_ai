"""Read the sealed baseline in chronological order. Intermediate matrices stay on the runner."""
from collections import deque
import csv,io,json,os,sys
import numpy as np
import train10 as ml
import rank_ic as ic
import clean,factors
from vault import Draft

def frame(day,payload,arr,*,bars=False):
    reader=csv.reader(io.StringIO(payload.decode('utf8'),newline=''))
    if next(reader)!=clean.COLUMNS or arr.dtype!=factors.DTYPE:
        raise ValueError('schema')
    prices={};eligible={}
    for r in reader:
        key=(int(r[1]=='KOSDAQ'),r[2].encode('ascii'))
        if key in prices or r[0]!=day:
            raise ValueError('key')
        if r[12]=='OK':
            prices[key]=(r[16],float(r[18]),float(r[21]),float(r[19]),float(r[20]),int(r[4]))
            if bars:
                # Nonpositive codes describe why this bar did not receive a B rank.
                reason=-3 if r[13] not in clean.COMMON else -2 if int(r[23])<252 else -1 if float(r[24])<2e9 else 0
                prices[key]+=(*map(int,r[5:9]),reason)
        else:
            prices[key]=None if r[12]=='NO_VOLUME' else False
        if r[-1]=='1':
            eligible[key]=r[3]
    keys=list(zip(arr['market'].tolist(),arr['ticker'].tolist()))
    if len(keys)!=len(eligible) or set(keys)!=set(eligible):
        raise ValueError('coverage')
    x=np.ascontiguousarray(arr['values'])
    return (day,prices,keys,x,ic.groups(arr['market'],x[:,44])),eligible

def industry(keys,names,book,x):
    # Freeze classification on signal date. Unmatched, renamed and small groups are neutral.
    groups={}
    for i,k in enumerate(keys):
        ref=book.get(k[1].decode())
        if ref and ref[0].replace(' ','')==names[k].replace(' ',''):
            groups.setdefault(ref[1],[]).append(i)
    rel=np.full(len(keys),np.nan)
    for ii in groups.values():
        if len(ii)>=5:
            v=x[ii,2]
            rel[ii]=(v.sum()-v)/(len(ii)-1)
    valid=np.isfinite(rel)
    if valid.sum()>=20:
        rel[valid]=(ic.ranks(rel[valid,None])[:,0]-.5)/valid.sum()-.5
    else:
        rel[:]=np.nan
    return rel

def barrier(path,tp,sl,h):
    # Ratio array N x days x (O,C,H,L). -1 unknown, 0 timeout, 1 target, 2 stop.
    a=path[:,:h]
    op,cl,hi,lo=a.transpose(2,0,1)
    event=np.where(~np.isfinite(op),-1,np.where(op>=1+tp-1e-10,1,
          np.where(lo<=1-sl+1e-10,2,np.where(hi>=1+tp-1e-10,1,0))))
    k=np.argmax(event!=0,1)
    return event[np.arange(len(k)),k].astype('int8')

def build(frames,books):
    hist=[];pending=deque();ids={};dates=[];coverage={}
    atr={};signals={};full={};last=''
    for t,names in frames:
        day,px,keys,x,g=t
        if day>'20261211':
            break
        if day<=last:
            raise ValueError('order')
        last=day
        if day>='20181201':
            dates.append(day)
            rows=[]
            for k,p in px.items():
                if p:
                    j=ids.setdefault(k,len(ids))
                    rows.append((j,int(p[0]),*p[1:]))
            full[day]=np.asarray(rows,dtype='float64')
        if day>='20140101':
            if len(x)<100 or not np.isfinite(x).all():
                raise ValueError('feature availability')
            market=np.array([k[0] for k in keys])
            med=np.median(x[:,2])
            above=float(np.mean(x[:,20]>0))
            long=float(np.mean(x[:,21]>0))
            local=np.array([np.mean(x[market==m,20]>0) for m in (0,1)])
            snap=max((a for a in books if a<=day),default='')
            sec=industry(keys,names,books.get(snap,{}),x)
            idx=np.array([ids[k] for k in keys]) if day>='20181201' else np.full(len(keys),-1)
            # Latest-day full ranks need no future prices.
            atr[day]=x[:,32].copy()
            signals[day]=(idx,market,sec,np.array([above,long,med,np.mean(x[:,0]>0),
                          np.mean(x[:,24]>-.001),np.mean(x[:,25]<.001),np.median(x[:,30]),*local]),
                          ml.sc.percentiles(x).astype('float32') if day>'20261127' else None)
        pending.append(t)
        if len(pending)<21:
            continue
        obs=ml.observation(pending)
        if obs is not None:
            hist.append(obs)
        start= pending[0][0]
        if start>='20140101':
            k0=pending[0][2]
            path=np.empty((len(k0),20,4),dtype='float64')
            missing=(None,np.nan,np.nan,np.nan,np.nan)
            for j in range(20):
                d=pending[j+1][1]
                path[:,j,:]=[(d.get(k) or missing)[1:5] for k in k0]
            end=pending[20][1]
            # The panel segment ID changes on any intervening break. Truncate at the first break.
            broken=[i for i,k in enumerate(k0) if not end.get(k) or end[k][0]!=pending[0][1][k][0]]
            for i in broken:
                k=k0[i]
                for j in range(20):
                    p=pending[j+1][1].get(k)
                    if not p or p[0]!=pending[0][1][k][0]:
                        path[i,j:]=np.nan
                        break
            path/=path[:,0:1,0:1].copy()
            if obs is None:
                raise ValueError('unusable signal date')
            obs.dlabel=barrier(path,.15,.07,20)
            obs.clabel=barrier(path,.10,.05,10)
            # Additional risk study fields. Clip the 20th close for timeout cases only.
            obs.timeout=np.where(obs.dlabel==0,np.clip(path[:,19,1]-1,-.07,.15),0.)
            obs.end20=day
        pending.popleft()
        if day.endswith('01') and day>='20190101':
            print('BARS_CHECKED',day,flush=True)
    if last!='20261211':
        raise ValueError('baseline')
    # Mature ten-day labels for the final year training cutoff, and all recent signal rows.
    for _ in range(10):
        obs=ml.observation(pending)
        hist.append(obs)
        pending.popleft()
    if hist[-1].date!='20261127':
        raise ValueError('boundary')
    nids=len(ids)
    arr=np.full((len(dates),nids,6),np.nan,dtype=np.float64)
    for j,d in enumerate(dates):
        rows=full.pop(d)
        arr[j,rows[:,0].astype(int)]=rows[:,1:]
    np.save('bars.npy',arr)
    del arr
    # Rebuild the exact annual ridge scores from the shared training routine.
    lookup={}
    for yr in range(2019,2027):
        train,valid=ml.split(hist,yr)
        seq,_=ml.select(train)
        config=('cross',50,.03)
        mod=ml.fit(train,seq,config)
        complete=ml.fit(train,seq+[i for i in range(50) if i not in seq],config)
        check=np.mean([ml.daily_ic(ml.pred(mod,z)[:,None],z.relative)[0] for z in valid])
        if abs(check-REFERENCE[yr-2019])>1e-6:
            raise ValueError('baseline rank mismatch')
        print('RIDGE_OK',yr,len(valid),round(float(check),7),flush=True)
        lookup[yr]=mod,complete
    bydate={d.date:d for d in hist}
    ptr=[0];inputs=[];out=[];meta=[];market=[]
    for day,(ix,m,sec,regime,z) in signals.items():
        d=bydate.get(day)
        if d is not None:
            z=d.x
        if z is None:
            raise ValueError('input alignment')
        f=len(ix)
        initial=np.full(f,np.nan)
        if day>='20190101':
            scores=[ml.sc.basis(z[:,mod['features']],mod['family'])@ml.sc.coefficients(mod)
                    for mod in lookup[int(day[:4])]]
        else:
            scores=[initial,initial]
        market.append(regime)
        inputs.append(z.astype('float32'))
        miss=np.full(f,-1)
        out.append(np.column_stack([ix,m,sec,*scores,getattr(d,'dlabel',miss),getattr(d,'clabel',miss),atr[day],getattr(d,'timeout',miss)]))
        ptr.append(ptr[-1]+f)
        meta.append([day,getattr(d,'end20','99999999'),getattr(d,'exit','99999999')])
    np.save('z.npy',np.concatenate(inputs))
    np.save('rows.npy',np.concatenate(out))
    np.save('market.npy',np.stack(market))
    with open('days.json','w') as file:
        json.dump([dates,ptr,meta],file)
    print('PREPARED',len(dates),len(ptr)-1,ptr[-1],nids,flush=True)

REFERENCE=[0.13935424157272053, 0.10575596498518737, 0.11945275911149615, 0.1493119193972933, 0.14477805147904288, 0.13942005179915376, 0.14033377121116675, 0.12279802914107643]


if __name__=='__main__':
    try:
        key=os.environ['KRX_TOKEN'].strip()
        if not key:
            raise ValueError('empty key')
        with open('industries.json') as f:
            build(ic.stream(Draft(),key,reader=frame),json.load(f))
    except Exception as exc:
        import traceback
        print('PANEL_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
