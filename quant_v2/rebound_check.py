"""Post-selection sensitivity analysis, not an independent holdout."""
from rebound import Study,emit,portfolio,main
from collections import Counter
import random,traceback
import numpy as np

TAGS=['weak','afterWeak']
class Check(Study):
    def __init__(self):
        super().__init__()
        self.pop=[];self.gap=Counter()
    def load(self,store,key):
        self.flow={}
    def observe(self,q,ref,raw,m,ranks,score):
        d,px,keys,x,_=q[0]
        t=len(self.stream)
        prior=np.array([self.prev.get(k,(np.nan,))[0]>=90 for k in keys])
        hi=score>=90
        br=(x[:,20]>0).mean()
        before=self.breadth[-1] if t else br
        self.breadth.append(br)
        if d>='20260101':
            gap=prior&~np.isfinite(score)
            if gap.any():
                self.gap['days']+=1;self.gap['n']+=gap.sum()
                self.gap['allow']+=int(m>=3);self.gap['match']+=int(np.all(prior==gap))
        self.prev={k:(v,) for k,v in zip(keys,score)}
        ix=np.argsort(ranks)
        ranked=[(keys[i],float(np.clip(2*x[i,32],.04,.12))) for i in ix[:10]]
        picks={};pop={}
        for mode,flag in zip(TAGS,[hi,prior]):
            if br>before or not flag.any():continue
            selected=[(keys[i],0.) for i in ix if flag[i]]
            picks[mode]=selected[:10]
            picks[mode+'top']=ranked[:len(selected)]
            if before-br>=.05:picks[mode+'fall']=selected[:10]
            if before>br:picks[mode+'strict']=selected[:10]
            if br<.20:picks[mode+'deep']=selected[:10]
            if br>=.20:picks[mode+'mild']=selected[:10]
            pop[mode]=(keys,selected)
        self.pop.append(pop)
        self.stream.append((d,px,ranked if m>=3 else [],picks))
    def finish(self,final):
        self.stream.append((final[0],final[1],[],{}))
        emit('cause','recent',values=[self.gap[k] for k in ['days','n','allow','match']])
        windows={'pool':('2022','2027'),'early':('2022','2026'),'recent':('2026','2027')}
        for y in range(2022,2026):windows[str(y)]=(str(y),str(y+1))
        controls={'normal':{},'slip':dict(slip=.0015),'delay':dict(lag=2),'one':dict(slots=1),
                  'loss':dict(cut=1),'cap':dict(limit=1.03)}
        for w,(lo,hi) in windows.items():
            idx=[i for i,z in enumerate(self.stream) if lo<=z[0]<hi]
            if not idx:continue
            a,b=idx[0],idx[-1]
            for key,opt in controls.items():
                if w.isdigit() and key!='normal':continue
                base,bret=portfolio(self.stream,a,b,**opt)
                emit('ref',w,key,values=base)
                for tag in TAGS:
                    for h in (1,3):
                        stats,r=portfolio(self.stream,a,b,tag,h,**opt)
                        log=np.log1p(r)-np.log1p(bret)
                        block=np.add.reduceat(log,np.arange(0,len(log),20))
                        emit('probe',w,key,tag,h,values=stats+[100*np.expm1(np.sort(block)[:-2].sum()),
                            100*np.expm1(np.sort(log)[:-5].sum()),100*np.expm1(block.min()),100*np.expm1(block.max())])
                        if key=='normal' and not w.isdigit():
                            for alt in ('top','fall','strict','deep','mild'):
                                stats,_=portfolio(self.stream,a,b,tag+alt,h,**opt)
                                emit('subset',w,alt,tag,h,values=stats)
        # Same candidate counts on precisely the selected dates. No future eligibility filters.
        rng=random.Random(261214)
        for tag in TAGS:
            for row in self.stream:row[3].pop("random",None)
            for version in ('all','shuffle'):
                scores={(w,h):[] for w in ['pool','recent'] for h in [1,3]}
                first=next(i for i,z in enumerate(self.stream) if z[0]>='20260101')
                for rep in range(200):
                    for t,g in enumerate(self.pop):
                        if tag not in g:continue
                        keys,sel=g[tag];n=min(len(sel),10)
                        choice=([(k,0.) for k in rng.sample(keys,n)] if version=='all' else rng.sample(sel,n))
                        self.stream[t][3]['random']=choice
                    for (w,h),out in scores.items():
                        out.append(portfolio(self.stream,0 if w=='pool' else first,len(self.stream)-1,'random',h)[0][0])
                for (w,h),out in scores.items():
                    value=portfolio(self.stream,0 if w=='pool' else first,len(self.stream)-1,tag,h)[0][0]
                    emit('random',w,version,tag,h,values=[value,*np.percentile(out,[5,50,95]),sum(x>=value for x in out)])

if __name__=='__main__':
    try:main(Check())
    except Exception as exc:
        print('CHECK_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
