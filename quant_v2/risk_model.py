"""Training and diagnostics for the swing risk study. No keys or per-symbol logging."""
from pathlib import Path
import ctypes as ct
import datetime as dt
import json
import numpy as np
from swing_sim import tax,can_buy,event
from swing import Research,PERIODS

COST=.0005
START=100_000_000.
OUT='final dd trades win avg life exposure stop early target unknown model forced width worst loss'.split()
ENTRY=['ridge','all50','logitC','utility','mix']
POLICIES=['full','wide','step','risk','both','trend','half']
# Width < 0 indicates an ATR multiple. Delay counts initial unprotected sessions.
EXITS={'D':(.07,0,0,0),'close':(.07,0,1,0),'atr15':(-1.5,0,0,0),
       'atr2':(-2.,0,0,0),'atr25':(-2.5,0,0,0),'atr2c':(-2.,0,1,0),
       'score':(.07,0,0,1),'atrscore':(-2.,0,0,1),'scorec':(.07,0,1,1),
       'wait1':(.07,1,0,0),'wait2':(.07,2,0,0),'wait3':(.07,3,0,0),
       'wait5':(.07,5,0,0),'wait10':(.07,10,0,0),'none':(0.,0,0,0)}
TARGETS=[10,15,20]
DURATIONS={**PERIODS,'post':('20230101','20261211')}
BASIC='ridge/0/full/D/15'
PROB='logitC/1/full/D/15'

def allocation(policy,br,long,median):
    # Exposure applies to fresh positions. No forced liquidation to meet a lower ceiling.
    step=np.where(br>=.55,1.,np.where(br>=.40,.6,.3))
    weights={'full':np.ones_like(br),'wide':(br>=.5)*1.,'step':step,'risk':np.ones_like(br),
             'both':step,'trend':((br>=.5)&(long>=.5)&(median>0))*1.,'half':np.full_like(br,.5)}
    return np.ascontiguousarray(weights[policy],dtype=float),.005 if policy in ('risk','both') else 0.

def fit_utility(rows,z,market):
    # Additive fit statistics, one unit of weight per signal date. 3 polynomial terms per feature.
    _,ptr,meta=json.loads(Path('days.json').read_text())
    grams={};cross={};valid=0
    output=np.full(len(rows),np.nan)
    def design(i):
        sl=slice(ptr[i],ptr[i+1])
        x=z[sl].astype(float)
        return np.column_stack([x,x*x,x*x*x,x*(2*market[i,0]-1),x*(2*market[i,1]-1)])
    # Compute each complete date's sufficient statistics once, indexed by label maturity year.
    for i,(day,end,_) in enumerate(meta):
        if end=='99999999' or end>='20260101':continue
        sl=slice(ptr[i],ptr[i+1])
        cls=rows[sl,5]
        keep=cls>=0
        if keep.sum()<100:continue
        x=design(i)[keep]
        x-=x.mean(axis=0)
        value=np.where(cls==1,.15,np.where(cls==2,-.07,rows[sl,8]))[keep]
        y=value+.5*np.minimum(value,0)
        key=int(end[:4])
        if key not in grams:
            grams[key]=np.zeros((x.shape[1],x.shape[1]))
            cross[key]=np.zeros(x.shape[1])
        grams[key]+=x.T@x/len(x)
        cross[key]+=x.T@(y-y.mean())/len(x)
        valid+=1
    for yr in range(2019,2027):
        usable=[k for k in grams if k<yr]
        gram=sum(grams[k] for k in usable);rhs=sum(cross[k] for k in usable)
        coef=np.linalg.solve(gram+.03*np.trace(gram)/len(gram)*np.eye(len(gram)),rhs)
        for i,(d,_,_) in enumerate(meta):
            if int(d[:4])==yr:
                output[ptr[i]:ptr[i+1]]=design(i)@coef
    print('RISK_FIT',valid,len(coef),flush=True)
    return output

class Ledger:
    def __init__(self,bars,dates,atr,strength):
        self.bars=bars;self.dates=dates;self.atr=atr;self.strength=strength
        self.n,self.m,_=bars.shape
        self.tax=np.array([tax(d) for d in dates])
        self.periods={}
        for p,(a,b) in DURATIONS.items():
            hits=[i for i,d in enumerate(dates) if a<=d<=b]
            if not hits:continue
            i,j=hits[0],hits[-1]
            begin,finish=(a,b) if b.endswith('1231') else (dates[i],dates[j])
            days=(dt.datetime.strptime(finish,'%Y%m%d')-dt.datetime.strptime(begin,'%Y%m%d')).days+1
            self.periods[p]=i,j,365.2425/days
        self.fn=ct.CDLL(str(Path(__file__).resolve().with_name('risk_account.so'))).simulate
        integer=ct.c_int;num=ct.c_double
        arr=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
        ids=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
        self.fn.argtypes=[integer,integer,arr,arr,ids,arr,arr,arr,integer,integer,num,num,integer,
                          integer,integer,num,num,num,integer,arr,arr]
        self.fn.restype=integer
        if bars.shape!=(self.n,self.m,6) or atr.shape!=strength.shape or atr.shape!=(self.n,self.m):
            raise ValueError('matrix shape')
    def run(self,orders,alloc,rule,tp,period,slip=COST,cut=.30,lag=1,curve=False):
        cap,risk=alloc
        if orders.shape!=(self.n,10) or cap.shape!=(self.n,):raise ValueError('orders')
        i,j,power=self.periods[period]
        out=np.empty(16);series=np.empty(j-i+1)
        error=self.fn(self.n,self.m,self.bars,self.tax,orders,self.atr,self.strength,cap,
                      i,j,tp/100,*EXITS[rule],risk,slip,cut,lag,out,series)
        if error:raise ValueError('ledger invariant '+str(error))
        result=dict(zip(OUT,out.tolist()))
        result.update(cagr=(out[0]/START)**power-1,ret=out[0]/START-1)
        if curve:return result,series
        return result

class Experiment(Research):
    def __init__(self):
        super().__init__()
        self.pred['logitC']=np.load('logitC.npy',mmap_mode='r')
        util=fit_utility(self.rows,self.xx,self.reg)
        bars,dates=self.env
        n,m=bars.shape[:2]
        a=np.zeros((n,m));strength=np.full((n,m),np.nan)
        self.picks={(model,sector):np.full((n,10),-1,dtype='int32') for model in ENTRY for sector in (0,1)}
        regimes=np.zeros((n,3))
        for t,(i,sl) in self.signal.items():
            v=self.rows[sl]
            ids=v[:,0].astype(int)
            if ids.min()<0 or ids.max()>=m or len(set(ids))!=len(ids):raise ValueError('security ids')
            a[t,ids]=v[:,7]
            regimes[t]=self.reg[i,:3]
            u=util[sl]
            if not np.isfinite(u).all() or not np.all(v[:,7]>0):raise ValueError('signal')
            pp=self.pred['logitC'][sl]
            logit=.5*self.rank(v[:,3])+.5*self.rank(pp[:,1]-.5*pp[:,2])
            norm=self.rank(u)
            strength[t,ids]=norm
            scores=dict(ridge=v[:,3],all50=v[:,4],logitC=logit,utility=u,
                        mix=.5*self.rank(logit)+.5*norm)
            for model,sc in scores.items():
                for sector in (0,1):
                    score=self.rank(sc)+.25*np.nan_to_num(v[:,2]) if sector else sc
                    top=np.lexsort((-self.xx[sl,44],-score))[:10]
                    self.picks[model,sector][t]=ids[top]
        self.ledger=Ledger(bars,dates,a,strength)
        self.alloc={p:allocation(p,*regimes.T) for p in POLICIES}
        self.period_cache={}
    def backtest(self,key,p,**kw):
        method,sector,policy,rule,tp=key.split('/')
        if kw.get('curve') or kw:
            return self.ledger.run(self.picks[method,int(sector)],self.alloc[policy],rule,int(tp),p,**kw)
        if (key,p) not in self.period_cache:
            self.period_cache[key,p]=self.ledger.run(self.picks[method,int(sector)],self.alloc[policy],rule,int(tp),p)
        return self.period_cache[key,p]
