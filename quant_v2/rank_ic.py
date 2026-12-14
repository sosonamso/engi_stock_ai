"""Single-factor, point-in-time rank diagnostics. Only aggregated statistics leave memory."""
import csv
from collections import deque
import hashlib
import io
import json
import math
import os
import sys

import numpy as np

import clean
import factors
import feature_store as fs
import panel
from vault import Draft


def ranks(x):
    """Average ranks within finite columns, 1 to n, with exact ties."""
    n = len(x)
    order = np.argsort(x, axis=0, kind='stable')
    z = np.take_along_axis(x, order, axis=0)
    i = np.arange(1, n+1)[:, None]
    change = z[1:] != z[:-1]
    edge = np.ones((1, x.shape[1]), bool)
    a = np.maximum.accumulate(np.where(np.vstack((edge,change)), i, 0), axis=0)
    b = np.minimum.accumulate(np.where(np.vstack((change,edge)), i, n+1)[::-1], axis=0)[::-1]
    result = np.empty_like(x, dtype=float)
    np.put_along_axis(result, order, (a+b)*0.5, axis=0)
    return result


def units(x):
    centered = ranks(x) - (len(x)+1)/2
    denom = np.sqrt((centered**2).sum(axis=0))
    return centered / np.where(denom>0, denom, np.nan)


def groups(markets, amount):
    # log1p(mean amount) preserves the liquidity order.
    if not np.isfinite(amount).all():
        raise ValueError('liquidity missing')
    g = np.zeros(len(amount), int)
    for m in (0, 1):
        mask = markets == m
        if mask.any():
            g[mask] = 5*m + ((ranks(amount[mask,None])[:,0]-.5)*5 / mask.sum()).astype(int)
    return g


def center(g, x):
    """Demean each column within frozen market x liquidity groups, finite rows only."""
    z = x.copy()
    for k in np.unique(g):
        idx = g==k
        v = x[idx]
        n = np.isfinite(v).sum(axis=0)
        z[idx] -= np.nansum(v, axis=0)/np.maximum(1,n)
    return z


def divide(a,b):
    return np.divide(a,b,out=np.full(np.shape(a), np.nan),where=b>0)


def profile(x):
    """Fix decile membership before observing any future outcomes."""
    samples = {}
    all_bins = np.full(x.shape, -1, dtype=np.int8)
    for j in range(x.shape[1]):
        good = np.isfinite(x[:,j])
        samples.setdefault(good.tobytes(), (good,[]))[1].append(j)
    for valid,cols in samples.values():
        n = int(valid.sum())
        if n:
            p = (ranks(x[np.ix_(valid,cols)])-.5)/n
            all_bins[np.ix_(valid,cols)] = (p*10).astype(int)
    return all_bins, list(samples.values())


def evaluate(x,g,ret,prof):
    """Daily IC, raw IC, peer-relative decile curve, raw tails, and missing-label stress."""
    bins, samples = prof
    obs = np.isfinite(ret)
    y = center(g,ret)
    k = x.shape[1]
    out = np.full((k,16),np.nan)
    for valid,cols in samples:
        joint = valid & obs
        if joint.sum()<100:
            continue
        sx = units(x[np.ix_(joint,cols)])
        sy = units(np.column_stack((y[joint],ret[joint])))
        out[cols,:2] = sx.T @ sy
    active = np.isfinite(out[:,0])
    # Columns 2..11 = bin Y means, 12..13 = raw low/high, then stress bounds.
    by = np.where(obs,y,0.)
    br = np.where(obs,ret,0.)
    for b in range(10):
        m = (bins==b) & obs[:,None]
        count = m.sum(0)
        out[:,2+b] = divide(by @ m, count)
        if b in (0,9):
            out[:,12+int(b==9)] = divide(br @ m,count)
    # Full-universe spread is a linear functional of returns. Demeaning its
    # weights includes every unknown observation's impact on the peer mean.
    if obs.all():
        out[:,14:16] = (out[:,11]-out[:,2])[:,None]
    else:
        high,low = bins==9, bins==0
        w = divide(high,high.sum(0))-divide(low,low.sum(0))
        w = center(g,w)
        partial = br @ w
        risk = np.abs(w[~obs]).sum(0)
        out[:,14],out[:,15] = partial-risk,partial+risk
    out[~active] = np.nan
    return out


def frame(day,payload,arr):
    reader = csv.reader(io.StringIO(payload.decode('utf8'),newline=''))
    if next(reader)!=clean.COLUMNS or arr.dtype!=factors.DTYPE:
        raise ValueError('schema')
    prices,eligible = {},set()
    for r in reader:
        if r[0]!=day or r[1] not in factors.MARKETS:
            raise ValueError('session')
        code = (int(r[1]=='KOSDAQ'),r[2].encode('ascii'))
        if code in prices:
            raise ValueError('duplicate')
        if r[12]=='OK':
            prices[code] = (r[16],float(r[18]),float(r[21]))
        elif r[12]=='NO_VOLUME':
            prices[code] = None
        else:
            prices[code] = False
        if r[-1]=='1':
            eligible.add(code)
    keys = list(zip(arr['market'].tolist(),arr['ticker'].tolist()))
    if len(keys)!=len(eligible) or set(keys)!=eligible or not all(prices[k] for k in keys):
        raise ValueError('feature/price keys')
    x = np.ascontiguousarray(arr['values'])
    return day,prices,keys,x,groups(arr['market'],x[:,44])


def stream(store,key,reader=frame):
    groups_by_q = panel.baseline()
    names,fp,plan,done,checks = fs.partitions(store,groups_by_q)
    prev = parent = ''
    totals = fs.empty()
    for label,sources in plan.items():
        if label not in done:
            raise ValueError('incomplete factors')
        data,meta = fs.checked(store,key,label,checks[label],parent)
        dates = []
        for src,files,st in fs.inputs(store,key,sources,names,fp,prev,groups_by_q):
            for day in st['sessions']:
                dates.append(day)
                a = factors.load(data[day+'.npy'])
                fs.record(totals,a,meta['sessions'][day]['coverage'])
                yield reader(day,files[day+'.csv'],a)
            prev = src
        if dates!=list(meta['sessions']) or totals!=meta['totals']:
            raise ValueError('partition totals')
        parent = done[label]
        print('RANK_VERIFIED',meta['last'],totals['rows'],flush=True)


def outcome(t,entry,exit_):
    """No future eligibility filter. Unknown payoffs never become zero returns."""
    _,start,keys,_,_ = t
    a,b = entry[1],exit_[1]
    r = np.full(len(keys),np.nan)
    cash = 0
    for i,k in enumerate(keys):
        op = a.get(k)
        cl = b.get(k)
        if op is None:  # absent or zero volume -> assume no fill
            cash += 1
            r[i] = 0.
        elif op and cl and start[k][0]==op[0]==cl[0]:
            r[i] = cl[2]/op[1]-1.
    return r,cash


def hac(series,lag=20):
    """Bartlett/Newey-West mean SE with 20 calendar-session lags and n/(n-1)."""
    n = np.isfinite(series).sum(axis=0)
    mu = np.nanmean(series,axis=0)
    e = np.nan_to_num(series-mu)
    v = (e*e).sum(0)
    for i in range(1,lag+1):
        v += 2*(1-i/(lag+1))*(e[i:]*e[:-i]).sum(0)
    se = np.sqrt(np.maximum(v,0)/(n*(n-1)))
    t = divide(mu,se)
    p = np.array([math.erfc(abs(a)/math.sqrt(2)) for a in t])
    return mu,se,t,p


def by(p):
    if not np.isfinite(p).all():
        raise ValueError('undefined hypothesis')
    m = len(p)
    order = np.argsort(p)
    i = np.arange(1,m+1)
    q = p[order]*m*(1/i).sum()/i
    out = np.empty_like(p)
    out[order] = np.minimum(1,np.minimum.accumulate(q[::-1])[::-1])
    return out


def era(day):
    return 0 if day<'20190101' else (1 if day<'20260101' else 2)


def analyse(frames):
    q = deque()
    entries = {5:1,10:1,20:1,11:2}  # 11 = delayed ten-session entry
    records = {h:[] for h in entries}
    dropped = {h:[0,0,0] for h in entries}
    sim = []
    last = ''
    def process():
        t = q[0]
        day,_,keys,x,g = t
        if not keys:
            return
        period = era(day)
        prof = profile(x)
        if period==0 and len(q)>10 and era(q[10][0])==0:
            common = np.isfinite(x).all(1)
            if common.sum()>=100:
                z = units(x[common])
                sim.append(np.abs(z.T@z))
        for h,e in entries.items():
            if len(q)<=h or era(q[h][0])!=period:
                dropped[h][period] += len(x)
                continue
            r,cash = outcome(t,q[e],q[h])
            stats = evaluate(x,g,r,prof)
            counts = [len(x),cash,int(np.isnan(r).sum())]
            records[h].append((day,q[h][0],period,stats,counts))
    for f in frames:
        if f[0]<=last:
            raise ValueError('session order')
        last=f[0]
        q.append(f)
        if len(q)>20:
            process()
            q.popleft()
    while q:
        process()
        q.popleft()
    corr = np.nanmedian(np.array(sim),axis=0)
    pairs = [[int(i+1),int(j+1),round(float(corr[i,j]),6)]
             for i,j in zip(*np.where(np.triu(corr,1)>=.85))]
    return records,dropped,pairs


def summarize(records,dropped,pairs):
    """One row per variable and horizon, plus counts. No instrument data or daily signals."""
    result = {'pairs':pairs,'spans':{},'rows':{}}
    for h,logs in records.items():
        blocks,spans = [],[]
        for period in range(3):
            portion = [z for z in logs if z[2]==period]
            a = np.stack([z[3] for z in portion])
            counts = np.sum([z[4] for z in portion],axis=0).tolist()
            spans.append([portion[0][0],portion[-1][0],portion[-1][1],len(a),*counts,dropped[h][period]])
            ic = a[:,:,0]
            avg,se,t,p = hac(ic)
            adjusted = by(p)
            delta = a[:,:,11]-a[:,:,2]
            raw = a[:,:,13]-a[:,:,12]
            num = np.isfinite(ic).sum(0)
            blocks.extend([avg,se,t,p,adjusted,num,np.nanmean(a[:,:,1],axis=0),
                           np.nanmean(delta,axis=0),np.nanmean(raw,axis=0),
                           np.isfinite(delta).sum(0)])
            if period==1:
                years = np.array([int(z[0][:4]) for z in portion])
                blocks.extend([np.nanmean(ic[years==y],axis=0) for y in range(2019,2026)])
                blocks.extend(np.nanmean(a[:,:,2:16],axis=0).T)
                blocks.extend([np.sum(ic>0,axis=0)/num,np.sum(ic<0,axis=0)/num])
                spread,err,_,_ = hac(delta)
                blocks.append(err)
        result['spans'][h] = spans
        rows = np.array(blocks).T
        if not np.isfinite(rows).all():
            raise ValueError('undefined result')
        result['rows'][h] = [[float('%.8g'%v) for v in row] for row in rows]
    return result


def emit(report):
    # Keep log records small and check for truncation when consuming reports.
    digest = hashlib.sha256()
    def line(x):
        s = json.dumps(x,separators=(',',':'),allow_nan=False)
        digest.update((s+'\n').encode())
        print('RANK_AGG',s)
    line([report['spans'],report['pairs']])
    for h,rows in report['rows'].items():
        for j,row in enumerate(rows,1):
            if h==11:  # only the validation IC and spread for the timing check
                row = [row[i] for i in (10,11,14,17)]
            line([h,j,row])
    print('RANK_COMPLETE',digest.hexdigest(),flush=True)


if __name__=='__main__':
    try:
        secret = os.environ['KRX_TOKEN'].strip()
        if not secret:
            raise ValueError('empty key')
        emit(summarize(*analyse(stream(Draft(),secret))))
    except Exception as err:
        import traceback
        print('RANK_FAILED',type(err).__name__,[f.lineno for f in traceback.extract_tb(err.__traceback__)])
        sys.exit(1)
