"""Ablate high-score timing while keeping B ranks and the cash account fixed."""
from rebound import portfolio,emit,main
from rebound_check import Check
import traceback
import numpy as np

class Timing(Check):
    def observe(self,q,ref,raw,m,ranks,score):
        prev=self.breadth[-1] if self.breadth else -1
        super().observe(q,ref,raw,m,ranks,score)
        d,px,primary,picks=self.stream[-1]
        if primary:return
        br=self.breadth[-1]
        orders=[(q[0][2][i],0.) for i in np.argsort(ranks)[:10]]
        picks['allWait']=orders
        if br>prev:return
        active='afterWeak' in picks
        picks['breadth']=orders
        picks['active' if active else 'other']=orders
        picks['deepAll' if br<.2 else 'mildAll']=orders
        picks[('deep' if br<.2 else 'mild')+('Active' if active else 'Other')]=orders
        picks['equalCap']=picks.get('afterWeaktop',orders)
    def finish(self,final):
        self.stream.append((final[0],final[1],[],{}))
        windows={'pool':('2022','2027'),'early':('2022','2026'),'recent':('2026','2027')}
        for year in range(2022,2026):windows[str(year)]=(str(year),str(year+1))
        variants='base afterWeak afterWeaktop allWait breadth active other deepAll mildAll deepActive deepOther mildActive mildOther equalCap'.split()
        for w,(lo,hi) in windows.items():
            ix=[i for i,z in enumerate(self.stream) if lo<=z[0]<hi]
            if len(ix)<2:continue
            for tag,opt in [('normal',{}),('slip',dict(slip=.0015)),('one',dict(slots=1)),('delay',dict(lag=2))]:
                if w.isdigit() and tag!='normal':continue
                for k in variants:
                    n=sum(k in self.stream[i][3] for i in ix[:-1])
                    a,r=portfolio(self.stream,ix[0],ix[-1],k,1,**opt)
                    if k=='base':base=r
                    rel=np.log1p(r)-np.log1p(base)
                    blocks=np.add.reduceat(rel,np.arange(0,len(rel),20))
                    emit('timing',w,tag,k,values=[n,*a,100*np.expm1(np.sort(blocks)[:-2].sum())])
if __name__=='__main__':
    try:main(Timing())
    except Exception as exc:
        print('TIMING_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
