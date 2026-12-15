"""Fixed research grid. Print aggregates only. No daily production changes."""
from rebound import main, horizon, portfolio, blocks, emit
from collections import defaultdict
import traceback
import numpy as np

class Korea:
    def load(self,store,key):
        self.rows=[]
        self.events=defaultdict(list)
        self.prev={}
        self.br=None
        self.last={}

    def observe(self,q,ref,raw,m,ranks,score):
        d,px,keys,x,_=q[0]
        t=len(self.rows)
        br=(x[:,20]>0).mean()
        allow=br>=.5
        assert allow==(m>=3)
        old=np.array([self.prev.get(k,(np.nan,False)) for k in keys])
        prior=old[:,0]>=90
        hi=score>=90
        first=hi&(old[:,0]<90)
        clean=first&np.array([t>=20 and t-self.last.get(k,-100)>20 for k in keys])
        for i in np.flatnonzero(hi):self.last[keys[i]]=t
        rising=self.br is not None and br>self.br
        weak=self.br is not None and br<=self.br
        # Korean trend proxy: close > MA20 > MA60, MA60 rising,
        # near 252-session high, above low, positive 60-day relative strength.
        trend=(x[:,20]>0)&(x[:,22]>0)&(x[:,23]>0)&(x[:,24]>=-.25)&(x[:,25]>=.3)&(x[:,11]>0)
        tight=(x[:,31]<.75)&(x[:,41]<.8)&(x[:,26]>=-.08)&(x[:,26]<0)
        setup=trend&tight
        breakout=trend&(x[:,26]>=0)&(x[:,40]>=1.5)
        vcp=breakout&(old[:,1]>0)
        self.prev=dict(zip(keys,zip(score,setup)))
        self.br=br
        order=np.argsort(ranks)
        allmask=ranks>0
        def choose(mask):
            return [(keys[i],np.clip(2*x[i,32],.04,.12)) for i in order[mask[order]][:10]]
        primary=choose(allmask) if allow else []
        picks={}
        for name,mask in [('trigger',prior&weak),('weak',allmask&weak),('recover',allmask&rising),
                          ('high',hi),('first',first),('clean',clean),('persist',hi&prior),
                          ('deep',allmask&weak&(br<.2)),('mild',allmask&weak&(br>=.2)),
                          ('recover20',allmask&rising&(br<.2))]:
            if not allow:picks[name]=choose(mask)
        for name,mask in [('trend',trend),('setup',setup),('break',breakout),('vcp',vcp)]:
            picks[name]=choose(mask) if allow else []
        self.rows.append((d,px,primary,picks))
        for h in (1,5,10):
            if len(q)<=h:continue
            y=horizon(q,h)
            for name,mask,ctrl in [('first',first,hi&prior),('clean',clean,hi&prior),('persist',hi&prior,allmask),
                                   ('high',hi,allmask),('firstWait',first&(not allow),allmask),
                                   ('setup',setup&allow,trend),('break',breakout&allow,trend),
                                   ('vcp',vcp&allow,breakout),('trend',trend&allow,allmask)]:
                a=y[mask&np.isfinite(y)]
                if not len(a):continue
                c=y[ctrl&~mask&np.isfinite(y)]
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
                for name in 'base fail2 fail3 fail5 trigger weak recover deep mild recover20 high first clean persist trend setup break vcp'.split():
                    rows=self.rows
                    if name in ('trend','setup','break','vcp'):
                        rows=[(d,p,v[name] if name in v else [],{}) for d,p,b,v in rows]
                    fail=int(name[-1]) if name.startswith('fail') else None
                    a,y=portfolio(rows,idx[0],idx[-1],name,1,fail_day=fail,**opt)
                    if name=='base':base=y
                    log=np.log1p(y)-np.log1p(base)
                    chunk=np.add.reduceat(log,np.arange(0,len(y),20))
                    emit('kr',w,test,name,values=[*a,100*np.expm1(np.sort(chunk)[:-2].sum()),
                        *blocks(100*log,np.arange(len(y)))[1:],1*(y.mean()/y.std()*np.sqrt(252)) if y.std() else np.nan])

if __name__=='__main__':
    try:main(Korea())
    except Exception as exc:
        print('KR_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
