"""Independent trend template with prior price history and stepwise contracting ranges."""
from korea_lab import Korea, main, np, traceback
from rebound import horizon, portfolio, blocks, emit
from collections import deque

class Template(Korea):
    def load(self,store,key):
        super().load(store,key)
        self.hist={}
        self.setups=deque(maxlen=5)

    def warm(self,frame):
        current={}
        for k,p in frame[1].items():
            if not p:continue
            a=self.hist.get(k)
            if a is None or a[0]!=p[0]:a=(p[0],deque(maxlen=220))
            a[1].append(p[2:5])
            current[k]=a
        self.hist=current

    def observe(self,q,ref,raw,m,ranks,score):
        self.warm(q[0])
        d,px,keys,x,_=q[0]
        t=len(self.rows)
        allow=m>=3
        top=np.argsort(np.argsort(x[:,4],kind='stable'),kind='stable')>=.7*len(keys)
        mask=top&(x[:,24]>=-.25)&(x[:,25]>=.30)
        trend=np.zeros(len(keys),bool)
        contraction=trend.copy()
        for i in np.flatnonzero(mask):
            a=self.hist[keys[i]][1]
            if len(a)<220:continue
            c,h,l=np.asarray(a).T
            if not c[-1]>c[-50:].mean()>c[-150:].mean()>c[-200:].mean()>c[:-20].mean():continue
            trend[i]=True
            width=1-l[-30:].reshape(3,10).min(1)/h[-30:].reshape(3,10).max(1)
            contraction[i]=width[0]>width[1]>width[2]
        coil=trend&contraction&(x[:,41]<.8)&(x[:,26]>=-.08)&(x[:,26]<0)
        ready=set().union(*self.setups)
        pop=trend&(x[:,26]>=0)&(x[:,40]>=1.5)
        vcp=pop&np.array([k in ready for k in keys])
        self.setups.append({keys[i] for i in np.flatnonzero(coil)})
        order=np.argsort(ranks)
        strength=np.argsort(-x[:,4],kind='stable')
        def choose(mask,by):
            if not allow:return []
            return [(keys[i],np.clip(2*x[i,32],.04,.12)) for i in by[mask[by]][:10]]
        allmask=ranks>0
        primary=choose(allmask,order)
        picks={}
        for name,signal in [('trend',trend),('setup',coil),('break',pop),('vcp',vcp)]:
            picks[name]=choose(signal,order)
            picks[name+'RS']=choose(signal,strength)
        self.rows.append((d,px,primary,picks))
        if not allow:return
        for h in (1,5,10):
            if len(q)<=h:continue
            y=horizon(q,h)
            for name,signal,ctrl in [('trend',trend,allmask),('setup',coil,trend),('break',pop,trend),('vcp',vcp,pop)]:
                a=y[signal&np.isfinite(y)]
                if not len(a):continue
                c=y[ctrl&~signal&np.isfinite(y)]
                self.events[name,h].append((t,d,len(a),a.sum(),(a>0).sum(),a.mean(),
                    a.mean()-c.mean() if len(c) else np.nan,q[h][0]))

    def finish(self,final):
        self.rows.append((final[0],final[1],[],{}))
        print('LIMITS',self.rows[0][0],final[0],len(self.rows))
        windows=[('pool','2022','2027'),('early','2022','2026'),('recent','2026','2027')]
        windows += [(str(y),str(y),str(y+1)) for y in range(2022,2026)]
        for w,lo,hi in windows:
            idx=[i for i,r in enumerate(self.rows) if lo<=r[0]<hi]
            if len(idx)<2:continue
            for (name,h),ev in self.events.items():
                sub=[r for r in ev if lo<=r[1] and r[-1]<hi]
                if not sub:continue
                t,_,n,total,win,avg,diff,_=map(np.array,zip(*sub))
                ok=np.isfinite(diff)
                emit('cohort',w,name,h,values=[n.sum(),len(t),total.sum()/n.sum(),100*win.sum()/n.sum(),
                    avg.mean(),ok.sum(),diff[ok].mean() if ok.any() else np.nan,*blocks(diff,t),*blocks(avg,t)[1:]])
            for test,opt in [('normal',{}),('cost',dict(slip=.0015)),('gap',dict(cut=1.))]:
                if w.isdigit() and opt:continue
                for name in 'base trend setup break vcp trendRS setupRS breakRS vcpRS'.split():
                    rows=self.rows
                    if name!='base':
                        rows=[(d,p,v[name] if name in v else [],{}) for d,p,b,v in rows]
                    fail=int(name[-1]) if name.startswith('fail') else None
                    a,y=portfolio(rows,idx[0],idx[-1],name,1,fail_day=fail,**opt)
                    if name=='base':base=y
                    log=np.log1p(y)-np.log1p(base)
                    chunk=np.add.reduceat(log,np.arange(0,len(y),20))
                    emit('kr',w,test,name,values=[*a,100*np.expm1(np.sort(chunk)[:-2].sum()),
                        *blocks(100*log,np.arange(len(y)))[1:],1*(y.mean()/y.std()*np.sqrt(252)) if y.std() else np.nan])

if __name__=='__main__':
    try:main(Template())
    except Exception as exc:
        print('KR_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
