"""Fixed top-ten B, 54 next-session rules. Aggregate output, no credentials."""
from pathlib import Path
import ctypes as ct
import datetime as dt
import json
import sys
import traceback
import numpy as np
from risk_model import Ledger,fit_utility,allocation
from risk_study import emit,HASH

MODES=['O','L1','L2','L3','A05','A10','H1','H5','H20']
GAPS=[28,0,1,2,3,5]
KEYS=[m+'g'+str(g) for m in MODES for g in GAPS]
BASE=KEYS[0]
FAMILIES={'open':['O'],'pull':MODES[1:6],'break':MODES[6:]}
GROUPS={'all':KEYS,**{name:[k for k in KEYS if k.split('g')[0] in modes] for name,modes in FAMILIES.items()}}
PERIODS={'select':('20190101','20231231'),'check':('20240101','20251231'),
         'ytd':('20260101','20261211'),'eval':('20240101','20261211'),
         'full':('20190101','20261211')}
NAMES='final dd trades win avg life exposure stops early targets unknown forced loss offers failed ambiguous atopen intraday'.split()
COLS='cagr ret dd trades win avg life exposure stops early targets unknown forced loss offers failed ambiguous atopen intraday'.split()

def span(dates,a,b):
    t=[j for j,d in enumerate(dates) if a<=d<=b]
    i,j=t[0],t[-1]
    parse=lambda d:dt.datetime.strptime(d,'%Y%m%d')
    return i,j,365.2425/((parse(dates[j])-parse(dates[i])).days+1)

def training_input():
    """Rebuild only the utility model. Industry files are unnecessary for this arm."""
    dates,ptr,meta=json.loads(Path('days.json').read_text())
    rows=np.load('rows.npy',mmap_mode='r')
    x=np.load('z.npy',mmap_mode='r')
    market=np.load('market.npy')
    scores=fit_utility(rows,x,market)
    bars=np.load('bars.npy',mmap_mode='r')
    n,m=bars.shape[:2]
    orders=np.full((n,10),-1,dtype=np.int32)
    atr=np.zeros((n,m))
    br=np.zeros(n)
    index={d:i for i,d in enumerate(dates)}
    for j,(day,*_) in enumerate(meta):
        if day<'20190101':continue
        t=index[day];sl=slice(ptr[j],ptr[j+1]);z=rows[sl]
        sid=z[:,0].astype(int)
        if len(sid)<10 or not np.isfinite(scores[sl]).all() or min(sid)<0 or not np.all(z[:,7]>0):
            raise ValueError('model')
        orders[t]=sid[np.lexsort((-x[sl,44],-scores[sl]))[:10]]
        atr[t,sid]=z[:,7]
        br[t]=market[j,0]
    if dates[-1]!='20261211' or np.any(orders[index[min(d for d in dates if d>='20190101')]:]<0):
        raise ValueError('date range')
    return bars,dates,orders,atr,allocation('wide',br,br,br)[0]

def execution(mode,gap,prev,op,hi,lo,atr,peaks,through=0.):
    # Gap is an upper bound. The intraday breakout price may exceed the opening cap.
    permitted=(op>0)&(prev>0)&(op<=prev*(1+gap/100)+1e-9)
    if mode=='O':
        price=op
    elif mode[0] in ('L','A'):
        frac={'L1':.01,'L2':.02,'L3':.03,'A05':.5*atr,'A10':atr}[mode]
        level=prev*(1-frac)
        price=np.where(op<=level,op,np.where(lo<=level*(1-through),level,0.))
    else:
        level=peaks[int(mode[1:])]*1.001
        price=np.where(op>=level,op,np.where(hi>=level*(1+through),level,0.))
    return np.ascontiguousarray(np.where(permitted & (price>0),price,0.),dtype=np.float64)

def prepare(bars,orders,atr,lag=1):
    t=np.arange(len(orders))[:,None]
    ids=orders.clip(min=0)
    u=np.minimum(t+lag,len(orders)-1)
    # Signal-day levels stay frozen even when the stress test delays placement by a session.
    prev=bars[t,ids,2]
    op=bars[u,ids,1];hi=bars[u,ids,3];lo=bars[u,ids,4]
    peaks={}
    level=np.zeros_like(prev)
    for back in range(20):
        prev_day=bars[np.maximum(0,t-back),ids]
        high=np.where(prev_day[:,:,0]==bars[t,ids,0],prev_day[:,:,3],np.nan)
        level=np.maximum(level,high)
        if back+1 in (1,5,20):peaks[back+1]=np.where(t>=back,level,np.nan)
    return prev,op,hi,lo,atr[t,ids],peaks

def prices(key,data,through=0.):
    mode,gap=key.split('g')
    return execution(mode,int(gap),*data,through=through)

class Study:
    def __init__(self,bars,dates,orders,atr,cap):
        if orders.shape!=(len(bars),10) or cap.shape!=(len(bars),) or len(dates)!=len(bars):
            raise ValueError('study shape')
        if orders.max()>=bars.shape[1] or np.any(orders< -1):raise ValueError('order ids')
        self.ref=Ledger(bars,dates,atr,atr)
        self.orders,self.cap=orders,cap
        self.dates=dates
        self.data=prepare(bars,orders,atr)
        self.late=prepare(bars,orders,atr,2)
        self.windows={tag:span(dates,a,b) for tag,(a,b) in PERIODS.items()}
        self.windows.update({str(y):span(dates,str(y)+'0101',str(y)+'1231') for y in range(2019,2027)})
        self.windows.update({'fit'+str(y):span(dates,'20190101',str(y-1)+'1231') for y in range(2024,2027)})
        self.ref.periods.update(self.windows)
        self.fn=ct.CDLL(str(Path(__file__).resolve().with_name('entry_account.so'))).entry_account
        I=ct.c_int;D=ct.c_double
        A=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
        order=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
        self.fn.argtypes=[I,I,A,A,order,A,A,A,I,I,I,D,D,I,A,A,A]
        self.fn.restype=I

    def run(self,key,window,slip=.0005,lag=1,through=0.,permissive=False,cut=.30):
        level=prices(key,self.data if lag==1 else self.late,through) if isinstance(key,str) else key
        i,j,power=self.windows[window]
        out=np.zeros(len(NAMES));curve=np.zeros(j-i+1);closed=np.zeros((*self.orders.shape,3))
        if level.shape!=self.orders.shape or lag not in (1,2):raise ValueError('level')
        rc=self.fn(*self.ref.bars.shape[:2],self.ref.bars,self.ref.tax,self.orders,self.ref.atr,
                   self.cap,level,i,j,lag,slip,cut,int(permissive),out,curve,closed)
        if rc:raise ValueError('invariant '+str(rc))
        a=dict(zip(NAMES,out.tolist()))
        a.update(ret=a['final']/1e8-1,cagr=(a['final']/1e8)**power-1)
        if not np.isfinite(out).all() or (closed[:,:,1]>0).sum()!=a['trades']:raise ValueError('count')
        return a,curve,closed

    def check(self,window):
        actual,curve,_=self.run(BASE,window)
        expected,old=self.ref.run(self.orders,(self.cap,0.),'atr2c',15,window,curve=True)
        np.testing.assert_allclose(curve,old,rtol=1e-11,atol=1e-5)
        for k in ['trades','win','avg','life','early','dd','final','exposure','unknown','forced']:
            np.testing.assert_allclose(actual[k],expected[k],rtol=1e-11,atol=1e-9)
        return actual

def choose(results,keys=KEYS):
    good=[k for k in keys if results[k]['dd']>=-.2]
    return max(good or keys,key=lambda k:results[k]['cagr']),len(good)

def matched(closed,level):
    r,reason,age=closed.transpose(2,0,1)
    miss=(reason>0)&(level<=0)
    return [miss.sum(),(miss&(r>0)).sum(),(miss&(r<=0)).sum(),(miss&(reason==2)).sum(),
            (miss&(reason==1)&(age<=5)).sum(),r[miss].mean() if miss.any() else None]

def summarize(s):
    for tag in PERIODS:s.check(tag)
    print('ENTRY_REPLAY_OK',flush=True)
    for p in ['select','check','ytd','eval','full']:
        results={}
        _,_,closed=s.run(BASE,p)
        for k in KEYS:
            obj,curve,_=s.run(k,p)
            results[k]=obj
            emit('acc '+p+' '+k,[obj[f] for f in COLS])
            if p=='eval':
                emit('skip '+k,matched(closed,prices(k,s.data)))
                a,b,_=s.windows[p]
                ix=[t-a for t in range(a,b+1) if t==b or s.dates[t][:6]!=s.dates[t+1][:6]]
                emit('month '+k,(curve[ix]/1e8).tolist())
                alt=[]
                for opt in [dict(slip=.0015),dict(through=.002),dict(lag=2),dict(permissive=True),dict(cut=1.)]:
                    obj=s.run(k,p,**opt)[0]
                    alt.extend((obj['cagr'],obj['dd']))
                emit('stress '+k,alt)
        if p=='select':
            frozen={group:choose(results,keys) for group,keys in GROUPS.items()}
            emit('selected',frozen)
    walk=prices(BASE,s.data)
    for y in range(2019,2027):
        tag=str(y)
        if y>=2024:
            fit={k:s.run(k,'fit'+tag)[0] for k in KEYS}
            k,good=choose(fit)
            i,j,_=s.windows[tag]
            walk[i:j+1]=prices(k,s.data)[i:j+1]
            emit('lock '+tag,[k,good])
        yr=[]
        for k in KEYS:
            a=s.run(k,tag)[0]
            yr.append([a['ret'],a['dd']])
        emit('yr '+tag,yr)
    adaptive=s.run(walk,'eval')[0]
    emit('adaptive',[adaptive[k] for k in COLS])
    print('RS_COMPLETE',HASH.hexdigest(),flush=True)

if __name__=='__main__':
    try:
        summarize(Study(*training_input()))
    except Exception as exc:
        print('ENTRY_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
