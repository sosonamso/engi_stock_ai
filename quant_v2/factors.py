"""EngiStock daily factors. Every window ends at the given market close."""
import csv
import io
import json

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import clean

NAMES = (
    'ret_1', 'ret_5', 'ret_20', 'ret_60', 'ret_120',
    'mom_60_5', 'accel_5', 'pos_20', 'best_20', 'worst_20',
    'rs_5', 'rs_20', 'beta_60', 'resid_20', 'resvol_20',
    'down_rs_60', 'up_rs_60', 'corr_60', 'eff_20', 'trend_60',
    'ma_gap_20', 'ma_gap_60', 'ma_spread', 'ma_slope', 'high_252',
    'low_252', 'pivot_20', 'base_60', 'high_age', 'range_pos',
    'vol_20', 'vol_ratio', 'atr_pct', 'atr_ratio', 'range_ratio',
    'downvol', 'mdd_60', 'gap', 'intraday', 'clv',
    'rvol', 'dryup', 'vtrend', 'vz', 'liquidity',
    'money_share', 'signed_vol', 'cmf', 'pv_corr', 'illiq',
)
MARKETS = ('KOSPI', 'KOSDAQ')
PERIOD = 252
DTYPE = np.dtype([('market','u1'), ('ticker','S6'), ('values','<f8',(50,))])


def ratio(a,b):
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.where(b == 0, np.nan, a/b)


def centered(x):
    delta = x - x[..., :1]  # a constant series must have exactly zero variance
    return delta - delta.mean(axis=-1,keepdims=True)


def sd(x):
    return np.sqrt((centered(x)**2).sum(axis=-1)/(x.shape[-1]-1))


def corr(x,y):
    x,y = centered(x),centered(y)
    return np.clip(ratio((x*y).sum(-1),np.sqrt((x*x).sum(-1)*(y*y).sum(-1))), -1,1)


def regress(r,b):
    # 80 returns, 21 windows. First 20 fits end BEFORE their residual date.
    rw = sliding_window_view(r,60,axis=-1)
    bw = sliding_window_view(b,60,axis=-1)
    dx = centered(bw)
    beta = ratio(((rw-rw[..., :1])*dx).sum(-1),(dx*dx).sum(-1))
    pred = rw[:,:20].mean(-1)+beta[:,:20]*(b[:,-20:]-bw[:,:20].mean(-1))
    return beta[:,-1],r[:,-20:]-pred


def compute(x, benchmark):
    """x: (stocks, 7, 252) in chronological order, benchmark: last 80 b per stock."""
    if x.shape[1:] != (7,252) or benchmark.shape != (len(x),80):
        raise ValueError('window shape')
    o,h,l,c,v,a,s = x.transpose(1,0,2)
    end = c[:,-1]
    ret = [end/c[:,-1-n]-1 for n in (1,5,20,60,120)]
    r = c[:,-80:]/c[:,-81:-1]-1
    r20,r60,b60 = r[:,-20:],r[:,-60:],benchmark[:,-60:]
    beta,e = regress(r,benchmark)
    def conditional(mask):
        n = mask.sum(1)
        delta = np.where(mask,r60-b60,0).sum(1)
        return np.where((n>=10) & np.isfinite(b60).all(1),ratio(delta,n),np.nan)
    def excess(i,n):
        return ret[i] - (np.prod(1+benchmark[:,-n:],axis=1)-1)
    c20,c60 = c[:,-20:],c[:,-60:]
    h20,l20 = h[:,-20:],l[:,-20:]
    ma20,ma60 = c20.mean(1),c60.mean(1)
    w20 = h20.max(1)-l20.min(1)
    prev = c[:,-21:-1]
    tr = np.maximum(h20,prev)-np.minimum(l20,prev)
    clv = np.where(h20==l20,0,ratio(2*c20-h20-l20,h20-l20))
    v20,a20 = v[:,-20:],a[:,-20:]
    lv = np.log1p(v[:,-61:])
    vol = sd(r20)
    values = np.column_stack([
        *ret,
        c[:,-6]/c[:,-61]-1, ret[1]-(c[:,-6]/c[:,-11]-1),
        (r20>0).mean(1), r20.max(1), r20.min(1),
        excess(1,5), excess(2,20), beta, e.sum(1), sd(e),
        conditional(b60<0), conditional(b60>0), corr(r60,b60),
        ratio(abs(end-c[:,-21]),abs(c20-prev).sum(1)), corr(np.arange(60.),np.log(c60)),
        end/ma20-1, end/ma60-1, ma20/ma60-1, ma60/c[:,-70:-10].mean(1)-1,
        end/h.max(1)-1, end/l.min(1)-1, end/h[:,-21:-1].max(1)-1,
        1-l[:,-60:].min(1)/h[:,-60:].max(1), h[:,-60:][:,::-1].argmax(1),
        ratio(end-l20.min(1),w20),
        vol, ratio(sd(r20[:,-5:]),vol), tr[:,-14:].mean(1)/end,
        ratio(tr[:,-5:].mean(1),tr.mean(1)), ratio(h[:,-5:].max(1)-l[:,-5:].min(1),w20),
        np.sqrt((np.minimum(r20,0)**2).mean(1)),
        (c60/np.maximum.accumulate(c60,axis=1)-1).min(1),
        o[:,-1]/c[:,-2]-1,end/o[:,-1]-1,clv[:,-1],
        ratio(v[:,-1],v[:,-21:-1].mean(1)),
        ratio(v[:,-5:].mean(1),v[:,-25:-5].mean(1)),
        ratio(v20.mean(1),v[:,-80:-20].mean(1)),
        ratio(lv[:,-1]-lv[:,:-1].mean(1),sd(lv[:,:-1])),
        np.log1p(a20.mean(1)),
        ratio(s[:,-5:].mean(1),s[:,-25:-5].mean(1)),
        ratio((np.sign(r20)*v20).sum(1),v20.sum(1)),
        ratio((clv*v20).sum(1),v20.sum(1)),
        corr(r20,np.diff(lv[:,-21:],axis=1)),
        ratio(abs(r20),a20/1e8).mean(1)
    ])
    if values.shape!=(len(x),50) or np.isinf(values).any():
        raise ValueError('invalid factor result')
    return values


def dump(arr):
    buf=io.BytesIO()
    np.save(buf,arr,allow_pickle=False)
    return buf.getvalue()


def load(payload):
    return np.load(io.BytesIO(payload),allow_pickle=False)


class Window:
    """A stock keeps its identifier across interruptions, never its valid-day streak."""
    def __init__(self):
        self.ids={}
        self.n=0
        self.last=''
        self.prior=[{},{}]
        self.b=np.full((2,80),np.nan)
        self.ring=np.full((2048,7,PERIOD),np.nan)
        self.streak=np.zeros(2048,dtype=np.int64)

    def snapshot(self):
        # Retain only currently active instruments at checkpoints.
        ids = [k for k,i in self.ids.items() if self.streak[i]>0]
        indices=[self.ids[k] for k in ids]
        desc = dict(n=self.n,ids=ids,last=self.last,prior=self.prior)
        return {'index.json':json.dumps(desc,allow_nan=False).encode(),
                'window.npy':dump(self.ring[indices]),'streak.npy':dump(self.streak[indices]),
                'benchmark.npy':dump(self.b)}

    @classmethod
    def restore(cls,files):
        w=cls()
        spec=json.loads(files['index.json'])
        w.n,w.last,w.prior=spec['n'],spec['last'],spec['prior']
        w.ids={k:i for i,k in enumerate(spec['ids'])}
        w.expand(len(w.ids))
        w.ring[:len(w.ids)]=load(files['window.npy'])
        w.streak[:len(w.ids)]=load(files['streak.npy'])
        w.b=load(files['benchmark.npy'])
        return w

    def expand(self,n):
        if n>len(self.ring):
            extra=max(len(self.ring),n-len(self.ring))
            self.ring=np.concatenate([self.ring,np.full((extra,7,PERIOD),np.nan)])
            self.streak=np.concatenate([self.streak,np.zeros(extra,dtype=np.int64)])

    def push(self,day,payload,calculate=True):
        if day<=self.last:
            raise ValueError('date order')
        reader=csv.reader(io.StringIO(payload.decode('utf8'),newline=''))
        if next(reader)!=clean.COLUMNS:
            raise ValueError('clean schema changed')
        rows=[[],[]]
        denom=0
        seen=set()
        for r in reader:
            if r[0]!=day or r[1] not in MARKETS or (r[1],r[2]) in seen:
                raise ValueError('session identity')
            seen.add((r[1],r[2]))
            if r[13] not in clean.COMMON:
                if r[-1]!='0':
                    raise ValueError('eligibility')
                continue
            amount=int(r[7] or 0)*int(r[8] or 0)
            if amount>0:
                denom+=amount
            if r[12]!='OK':
                if r[-1]!='0':
                    raise ValueError('quality')
                continue
            m=0 if r[1]=='KOSPI' else 1
            k=str(m)+r[2]
            i=self.ids.setdefault(k,len(self.ids))
            prices=tuple(map(float,r[18:23]))
            if min(prices)<=0 or amount<=0:
                raise ValueError('nonpositive bar')
            rows[m].append((i,r[2],prices,amount,int(r[23]),int(r[-1])))
        if denom<=0 or not all(rows):
            raise ValueError('no market observations')
        self.expand(len(self.ids))
        slot=self.n%PERIOD
        active=np.zeros_like(self.streak)
        self.b[:,:-1]=self.b[:,1:].copy()
        selected=[]
        coverage=[]
        for m in (0,1):
            current={}
            returns=[]
            old=self.prior[m]
            for i,code,p,amount,valid,eligible in rows[m]:
                streak=1 if valid==1 else self.streak[i]+1
                if streak != valid:
                    raise ValueError('non-contiguous history')
                active[i]=streak
                self.ring[i,:,slot]=(*p,amount,amount/denom)
                if code in old and valid>=2:
                    returns.append(p[3]/old[code]-1)
                if eligible:
                    if valid<PERIOD:
                        raise ValueError('insufficient history')
                    selected.append((m,code,i))
                    current[code]=p[3]
            self.prior[m]=current
            coverage.append([len(old),len(returns)])
            self.b[m,-1]=sum(returns)/len(returns) if returns else np.nan
        self.streak=active
        self.n+=1
        self.last=day
        if not calculate:
            return None
        out=np.empty(len(selected),dtype=DTYPE)
        if selected:
            m,codes,ids=zip(*sorted(selected))
            out['market']=m
            out['ticker']=codes
            bars=np.roll(self.ring[list(ids)],-self.n%PERIOD,axis=-1)
            if not np.isfinite(bars).all():
                raise ValueError('missing history')
            out['values']=compute(bars,self.b[list(m)])
        return out,coverage,self.b[:,-1].copy()
