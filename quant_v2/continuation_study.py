"""B continuation at first +15%. Aggregate-only research. No broker access."""
import math,sys,traceback,json
from functools import lru_cache
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from payoff_study import panel
from entry_study import BASE,span
from breadth_study import emit
from trailing_study import Simulator,FEE,EPS,daily,draw
LONG='15-50-M20-60'
# Pre: information by previous close, plus today's known holding age. No trigger-day close.
# Close: a standing half-size limit sale, decide fate of remainder AFTER the close.
GROUPS=['B','all','next','fast','slow','trend','breadth','above','firm','breakout','strong','volume']
LEARN=['preNet','preEdge','pre30','endNet','endEdge','end30']
FIX=GROUPS+LEARN
def mean(v):
    return float(np.mean(v)) if len(v) else None
def auc(y,s):
    return roc_auc_score(y,s) if len(np.unique(y))==2 else None
def decide(key):
    return 'end' if key in ['next','above','firm','breakout','strong','volume'] or key.startswith('end') else 'pre'
def pct(x):
    return int(np.sum(x))
def horizon(sim,u,k,t):
    # Strictly future bars only. Exclude incomplete paths in the price-level diagnostic.
    tape,w=sim.tape(u,k)
    if u+60>sim.end:return None,1
    if not all(v[0] for v in tape[:60]):return None,2
    path=tape[t-u:60]
    high=max(a[3] for a in path)
    low=min(a[4] for a in path)
    first=0
    for _,o,c,h,l in path:
        if o>=1.30-EPS:first=1
        elif o<=1.10+EPS:first=-1
        elif l<=1.10+EPS:first=-1
        elif h>=1.30-EPS:first=1
        if first:break
    return [int(high>=1.30-EPS),int(high>=1.50-EPS),int(low<=1+EPS),int(first==1),int(first==-1),
            int(path[-1][2]>=1.15-EPS),high-1,path[-1][2]-1],0

def volume_rank(st):
    # Map cross-sectional relative volume rank only when available on that session.
    dates,ptr,meta=json.loads(Path('days.json').read_text())
    data=np.load('rows.npy',mmap_mode='r');x=np.load('z.npy',mmap_mode='r')
    ix={d:i for i,d in enumerate(dates)}
    vol=np.full(st.ref.bars.shape[:2],np.nan,dtype='float32')
    for j,(d,*_) in enumerate(meta):
        if d<'20190101':continue
        sl=slice(ptr[j],ptr[j+1]);sid=data[sl,0].astype(int)
        vol[ix[d],sid]=(x[sl,40]+1)/2
    return vol

def realization(sim,u,k,qty,last,slip,age):
    # First sale at the original +15% limit fill. Remainder is a market exit next available open.
    legs,row=Simulator.path(sim,u,k,qty,last,LONG,'',slip)
    assert row[3]==age
    if row[2]<=age:return legs,row
    tape,_=sim.tape(u,k)
    t=u+age
    for d in range(age+1,row[2]+1):
        ok,o,c,h,l=tape[d-1]
        if not ok:break
        if h==l and h<.72*tape[d-2][2] and u+d!=last:continue
        proceeds=(qty-qty//2)*o*(1-slip)*(1-FEE-sim.tax[u+d])
        a=legs[:d-1]+[(proceeds,0.)]
        r=sum(x[0] for x in a)/(qty*(1+slip)*(1+FEE))-1
        return a,(r,5,d,age,0.,0.,qty)
    return legs,row

class Continue(Simulator):
    def __init__(self,st,scores,reg,vol):
        super().__init__(st)
        self.scores=scores;self.reg=reg;self.vol=vol
        self.windows['walk']=span(st.dates,'20230101','20261211')
        self.st.windows['walk']=self.windows['walk']
        self.mods={};self.coin=0;self.prob=0.
    @lru_cache(None)
    def features(self,u,k,t):
        s=self.orders[u,k];age=t-u
        p=self.b[u+1,s,1]
        z=self.b[max(0,t-25):t+1,s]
        z=z[z[:,0]==z[-1,0]]
        assert len(z)>=6
        v=z[:,2];prev=v[-2];o,c,h,l=z[-1,1:5]
        oldhigh=z[-21:-1,3].max();ma=v[-21:-1].mean()
        slope=ma/v[-26:-6].mean()-1 if len(v)>6 else 0.
        # First 11 features are frozen before the day. Right-side close features only for deferred exits.
        priorvol=self.vol[t-1,s]
        rvol=self.vol[t,s]
        near=prev/oldhigh-1
        data=[age,(prev/p-1 if age>1 else 0.),prev/v[-6]-1,prev/ma-1,slope,near,
              self.atr[u,s],self.reg[t-1,0],self.reg[t-1,1],self.scores[u,k],
              priorvol if np.isfinite(priorvol) else .5]
        clv=(c-l)/(h-l) if h>l else .5
        data+= [c/p-1,c/h-1,clv,c/oldhigh-1,o/prev-1,
                self.reg[t,0]-self.reg[t-1,0],rvol if np.isfinite(rvol) else .5]
        flags={'all':True,'B':False,'next':False,'fast':age<=5,'slow':age>10,
               'trend':slope>0 and prev>=ma,'breadth':self.reg[t-1,0]>=.60,
               'above':c/p>=1.15-EPS,'firm':clv>=.75,'breakout':c>=oldhigh,
               'strong':c/p>=1.15-EPS and clv>=.75,'volume':np.isfinite(rvol) and rvol>=.75}
        return np.asarray(data,float),flags
    @lru_cache(None)
    def prediction(self,name,u,k,t):
        model,cut,prior=self.mods[self.years[t],name]
        x,_=self.features(u,k,t);n=11 if decide(name)=='pre' else len(x)
        a=x[None,:n]
        val=model.predict(a)[0] if name.endswith('Edge') else model.predict_proba(a)[0,1]
        return float(val),float(cut),float(prior)
    def keep(self,name,u,k,t):
        if name in LEARN:
            val,cut,_=self.prediction(name,u,k,t)
            return val>=cut
        if name=='coin':return self.random[u,k]<self.prob
        return self.features(u,k,t)[1][name]
    def path(self,u,k,qty,last,name,alert='',slip=.0005):
        short=Simulator.path(self,u,k,qty,last,'B','',slip)
        if name=='B' or short[1][1]!=2:return short
        age=short[1][2];t=u+age
        if name in LEARN and (self.years[t],name) not in self.mods:return short
        if self.keep(name,u,k,t):return Simulator.path(self,u,k,qty,last,LONG,'',slip)
        if decide(name)=='end' or (name=='coin' and self.latecoin):
            return realization(self,u,k,qty,last,slip,age)
        return short
    def observations(self,closed,last):
        out=[]
        for (u,k),(r,why,d,first,peak,low,qty) in closed.items():
            if why!=2:continue
            t=u+d
            x,flags=self.features(u,k,t)
            lg=Simulator.path(self,u,k,qty,last,LONG)[1]
            nx=realization(self,u,k,qty,last,.0005,d)[1]
            h,broke=horizon(self,u,k,t)
            out.append(dict(u=u,k=k,t=t,y=self.years[t],age=d,r=r,x=x,flags=flags,long=lg[0],nxt=nx[0],
                        e=lg[0]-r,e2=lg[0]-nx[0],extra=lg[2]-d,
                        h=h,miss=broke,closed=lg[1]!=6,qty=qty))
        return out
    def fit(self,observations):
        for yr in range(2023,2027):
            pivot=np.where(self.years==yr)[0][0]
            for key in LEARN:
                early=decide(key)=='pre'
                train=[z for z in observations if z['u']+60<pivot and z['closed'] and
                       (not key.endswith('30') or z['h'] is not None)]
                x=np.array([z['x'] for z in train])
                if early:x=x[:,:11]
                edge=np.array([z['e' if early else 'e2'] for z in train])
                if key.endswith('Edge'):
                    y=np.clip(edge,-.13,.22)
                    mod=make_pipeline(StandardScaler(),Ridge(alpha=80.))
                    mod.fit(x,y);scores=mod.predict(x)
                else:
                    y=np.array([z['h'][0] for z in train]) if key.endswith('30') else (edge>1e-8).astype(int)
                    if len(np.unique(y))<2:raise ValueError('no variation')
                    mod=make_pipeline(StandardScaler(),LogisticRegression(C=.04,max_iter=1000))
                    mod.fit(x,y);scores=mod.predict_proba(x)[:,1]
                # Fixed rule: retain upper third based only on historical fitted scores.
                cut=np.quantile(scores,2/3)
                self.mods[yr,key]=(mod,cut,y.mean())
                emit('fit/'+str(yr)+'/'+key,[len(train),y.mean(),cut])

def summarize(O):
    if not O:return [0]*21
    h=np.array([z['h'] for z in O if z['h'] is not None]).reshape(-1,8)
    e=np.array([z['e'] for z in O])
    q=np.array([z['e2'] for z in O])
    r=np.array([z['r'] for z in O])
    return [len(O),len(h),*h[:,:6].sum(0).astype(int),pct(e>1e-8),pct(e< -1e-8),
           r.mean(),mean(r+e),mean(e),np.median(e),mean(r+e-q),mean(q),pct(q>1e-8),
           mean([z['extra'] for z in O]),max(e),min(e),mean(np.minimum(e,.10))]

def diagnostic(S,O):
    emit('coverage',[len(O),sum(z['miss']==1 for z in O),sum(z['miss']==2 for z in O),
            len(set(z['t'] for z in O)),sum(z['qty']<2 for z in O),sum(not z['closed'] for z in O)])
    for per,events in [('all',O),('old',[z for z in O if z['y']<=2022]),('walk',[z for z in O if z['y']>=2023])]:
        emit('obs/'+per,summarize(events))
        for key in GROUPS[3:]:
            emit('bin/'+per+'/'+key,[summarize([z for z in events if z['flags'][key]==v]) for v in [True,False]])
        for label,mask in [('Q1',lambda z:z['age']<=3),('Q2',lambda z:4<=z['age']<=7),
                           ('Q3',lambda z:8<=z['age']<=12),('Q4',lambda z:13<=z['age']<=20),
                           ('pullback',lambda z:z['x'][11]<.10-EPS),
                           ('middle',lambda z:.10-EPS<=z['x'][11]<.15-EPS),
                           ('hold',lambda z:.15-EPS<=z['x'][11]<.20-EPS),
                           ('jump',lambda z:z['x'][11]>=.20-EPS)]:
            emit('bucket/'+per+'/'+label,summarize([z for z in events if mask(z)]))
        used=[z for z in events if z['h'] is not None]
        for i in range(18):
            x=np.array([z['x'][i] for z in used])
            y=np.array([z['h'][0] for z in used]);e=np.array([z['e'] for z in used])
            emit(f'contrast/{per}/{i}',[mean(x[y==1]),mean(x[y==0]),auc(y,x),mean(x[e>1e-8]),mean(x[e<=1e-8])])
    # The event date defines the forward interval. No post-event variables in the score.
    for key in LEARN:
        for tag,events in [('walk',[z for z in O if z['y']>=2023]),('eval',[z for z in O if z['y']>=2024])]:
            allr=[]
            for z in events:
                v,cut,prior=S.prediction(key,z['u'],z['k'],z['t'])
                allr.append((z,v,v>=cut,prior))
            emit('signal/'+tag+'/'+key,[summarize([z for z,v,k,d in allr if k==b]) for b in [True,False]])
            for target in ['30','50','actual','extra','clean']:
                a=[j for j in allr if (j[0]['closed'] if target in ('actual','extra') else j[0]['h'] is not None)]
                def label(z):
                    if target=='30':return z['h'][0]
                    if target=='50':return z['h'][1]
                    if target=='clean':return z['h'][3]
                    return int(z['e' if target=='actual' else 'e2']>1e-8)
                y=np.array([label(z) for z,v,k,d in a])
                pr=np.array([v for z,v,k,d in a]);sel=np.array([k for z,v,k,d in a],bool)
                prior=np.array([d for z,v,k,d in a])
                if tag=='walk' and target in ('actual','extra','30'):
                    # Resample 20-session calendar clusters, keeping same-day hits together.
                    cluster=np.array([z['t']//20 for z,_,_,_ in a])
                    _,groups=np.unique(cluster,return_inverse=True)
                    n=int(groups.max()+1)
                    freq=np.random.default_rng(81).multinomial(n,np.full(n,1./n),size=1500)
                    w=freq[:,groups]
                    idx=np.argsort(pr,kind='stable')
                    positive=(w*y)[:,idx];neg=(w*(1-y))[:,idx]
                    den=positive.sum(1)*neg.sum(1)
                    good=den>0
                    simauc=(positive*np.cumsum(neg,axis=1)).sum(1)[good]/den[good]
                    valid=(w[:,sel].sum(1)>0)&(w[:,~sel].sum(1)>0)
                    yy=w[valid]*y
                    gap=yy[:,sel].sum(1)/w[valid][:,sel].sum(1)-yy[:,~sel].sum(1)/w[valid][:,~sel].sum(1)
                    emit('band/'+key+'/'+target,[n,*np.quantile(simauc,[.025,.975]),*(np.quantile(gap,[.025,.975]) if len(gap) else [None,None])])
                emit('perf/'+tag+'/'+key+'/'+target,[len(y),sum(y),auc(y,pr),pct(sel),pct(y[sel]),pct(y[~sel]),
                       mean((y-pr)**2),mean((y-prior)**2)])

def stats(S,O,key):
    keep=np.array([S.keep(key,z['u'],z['k'],z['t']) for z in O],bool)
    r=np.array([z['r'] for z in O])
    L=np.array([z['long'] for z in O])
    Q=np.array([z['nxt'] for z in O]) if decide(key)=='end' else r
    z=np.where(keep,L,Q)
    return [int(sum(keep)),len(z),mean(z),mean(z-r),mean(z-L),mean(z-Q),pct(z>r+1e-8),
        pct(z<r-1e-8),mean(L[keep]-Q[keep]),mean(L[~keep]-Q[~keep]),
        mean(z-r)-(max(z-r)/len(z)),float(max(z-r))]
def interval(curve,base):
    ret=np.log1p(daily(curve))-np.log1p(daily(base));n=len(ret)
    rnd=np.random.default_rng(7122)
    starts=rnd.integers(0,n,(3000,(n+19)//20))
    days=(starts[:,:,None]+np.arange(20))%n
    z=ret[days.reshape(3000,-1)[:,:n]].mean(1)*245
    return np.expm1(np.quantile(z,[.025,.975]))
def account(S,window,keys):
    a,b,p=S.windows[window]
    bench,nav,closed=S.simulate('B',window)
    o=S.observations(closed,b)
    emit('fixed/'+window,summarize(o))
    years=S.years[a:b+1]
    chosen={}
    for k in keys:
        z,v,c=S.simulate(k,window)
        if k=='B':
            np.testing.assert_allclose(v,S.st.run(BASE,window)[1],rtol=1e-8,atol=.0001)
        if k=='all':
            t=Simulator(S.st)
            t.windows[window]=S.windows[window]
            np.testing.assert_allclose(v,t.simulate(LONG,window)[1],rtol=1e-8,atol=.0001)
        year=[]
        for yr in np.unique(years):
            t=np.where(years==yr)[0]
            start=v[t[0]-1] if t[0] else 1e8
            year.append([yr,v[t[-1]]/start-1,draw(v[t]/start*1e8)])
        extra=interval(v,nav)
        stress=S.simulate(k,window,'',.0015)[0]
        emit('acct/'+window+'/'+k,[z,year,[*extra,*stress[:2]]])
        if window!='full':
            res=stats(S,o,k);chosen[k]=res[0]/len(o)
            emit('pair/'+window+'/'+k,res)
        if window=='walk':
            mi=[i-a for i in range(a,b+1) if i==b or S.days[i][:6]!=S.days[i+1][:6]]
            emit('mo/'+k,v[mi]/1e8)
    if window=='walk':
        # Same ex-ante information sets, same expected fraction retained, randomize independent by signal slot.
        for key in ['preNet','endNet']:
            S.prob=chosen[key];S.latecoin=key=='endNet'
            gen=np.random.default_rng(10171)
            z=[]
            for _ in range(150):
                S.random=gen.random(S.orders.shape)
                z.append(S.simulate('coin',window)[0][0])
            emit('shuffle/'+key,[S.prob,*np.quantile(z,[.025,.5,.975]),mean(np.array(z)<=S.simulate(key,window)[0][0])])

def run(st,scores,reg,vol,real=True):
    S=Continue(st,scores,reg,vol)
    S.st.check('full')
    stats0,nav,db=S.simulate('B','full')
    obs=S.observations(db,S.end)
    if real:
        assert len(obs)==220 and len(db)==929 and abs(nav[-1]-489430961.0849051)<1.
        np.testing.assert_allclose([mean([x['long'] for x in obs]),sum(x['e']>1e-8 for x in obs)],
                                   [.153400765,72],atol=1e-7)
    S.fit(obs);diagnostic(S,obs)
    for yr in range(2023,2027):
        group=[z for z in obs if z['y']==yr]
        emit('year/'+str(yr),summarize(group))
        for name in LEARN:
            emit('yrhold/'+str(yr)+'/'+name,summarize([z for z in group if S.keep(name,z['u'],z['k'],z['t'])]))
    for key in ['above','fast','breadth','strong','volume','trend','breakout','firm']:
        sample=[z for z in obs if z['y']>=2023 and z['h'] is not None]
        for label in [False,True]:
            arr=[z for z in sample if bool(z['flags'][key])==label]
            emit('complete/'+key+'/'+str(int(label)),summarize(arr))
    for per in ['full','eval','walk']:account(S,per,FIX)
    print('CONTINUATION_COMPLETE',flush=True)

def tests():
    from entry_study import Study
    d=np.arange('2018-12-01','2026-12-12',dtype='datetime64[D]')
    dates=[str(x).replace('-','') for x in d[np.is_busday(d)]]
    n=len(dates);u=dates.index('20230405')
    b=np.tile([1,100,100,102,98,100],(n,11,1)).astype(float)
    order=np.tile(np.arange(10,dtype='i'),(n,1))
    def create():
        st=Study(b,dates,order,np.full((n,11),.03),np.ones(n))
        return Continue(st,np.ones_like(order),np.full((n,2),.65),np.full((n,11),.55))
    b[u+2,0,1:5]=[102,109,120,101]
    b[u+3,0,1:5]=[106,115,128,104]
    b[u+4,0,1:5]=[113,116,133,111]
    sim=create()
    a=sim.path(u,0,100,n-1,'B')[1]
    q=sim.path(u,0,100,n-1,'next')[1]
    same=sim.path(u,0,100,n-1,'above')[1]
    assert a[2]==2 and q[2]==3 and same==q and .099<q[0]<.106 and .14<a[0]<.15
    z=horizon(sim,u,0,u+2)[0]
    assert z[0]==1 and z[1]==0 and z[4]==1
    # Changing trigger-day prices may never change prior-close features.
    x=sim.features(u,0,u+2)[0]
    b[u+2,0,1:5]=[110,119,120,108]
    other=create();y=other.features(u,0,u+2)[0]
    np.testing.assert_array_equal(x[:11],y[:11])
    assert not np.allclose(x[11:],y[11:])
    assert other.path(u,0,100,n-1,'above')==other.path(u,0,100,n-1,'all')
    assert other.path(u,0,100,n-1,'next')[1][2]==3
    print('CONTINUATION_TESTS_OK',flush=True)
if __name__=='__main__':
    try:
        if '--test' in sys.argv:tests()
        else:
            st,scores,_,reg=panel()
            run(st,scores,reg,volume_rank(st))
    except Exception as exc:
        print('CONTINUATION_ERROR',type(exc).__name__,[(a.name,a.lineno) for a in traceback.extract_tb(exc.__traceback__)],flush=True)
        sys.exit(1)
