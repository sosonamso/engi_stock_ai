"""Annual expanding calibration. Only anonymous grouped outcomes may be logged."""
import json, os, traceback
from collections import deque,defaultdict
import numpy as np
import swing_scores as s
from swing_scores import b

def horizon(q,n):
    _,px,keys,_,_=q[0]
    out=np.full(len(keys),np.nan)
    if len(q)<=n:return out
    cost=(1-.0005)*(1-.00015-s.tax(q[n][0]))/((1+.0005)*(1+.00015))
    for i,k in enumerate(keys):
        p=q[1][1].get(k)
        if not p or not 0<p[1]<=1.28*px[k][2]:continue
        for j in range(1,n+1):
            z=q[j][1].get(k)
            if not z or z[0]!=px[k][0]:break
        else:
            if z[3]==z[4] and z[2]<.72*q[n-1][1][k][2]:continue
            out[i]=100*(z[2]/p[1]*cost-1)
    return out

def report(split,groups):
    for tag,events in groups.items():
        a=np.array(events)
        valid=np.isfinite(a[:,3])
        v=a[valid,3]
        if len(v)<5:
            print('AUDIT',split,tag,len(events),len(v));continue
        dates=np.unique(a[valid,0])
        delta=np.array([np.mean(a[valid&(a[:,0]==d),5]) for d in dates])
        means=[round(float(np.nanmean(col)),3) if np.isfinite(col).any() else None for col in a.T[2:5]]
        print('AUDIT',split,tag,json.dumps([len(events),len(dates),len(set(a[valid,1])),len(v),*means,
          *[round(float(x),3) for x in (np.median(v),100*np.mean(v>0),100*np.mean(v<=-5),min(v),np.mean(delta),100*np.mean(delta>0))],
          int(np.isfinite(a[:,4]).sum()),int(np.isfinite(a[:,2]).sum())]))

class Freshness:
    """Session clock independent of label maturity at the end of a replay."""
    def __init__(self):
        self.step=-1
        self.last={}

    def advance(self):
        self.step+=1

    def first(self,key):
        if self.step<0:raise ValueError('no decision close')
        prior=self.last.get(key,-100)
        self.last[key]=self.step
        return self.step-prior>20


def main(observer=None):
    store=b.Draft();key=os.environ['KRX_TOKEN'].strip()
    if observer is not None:observer.load(store,key)
    q=deque();gram=np.zeros((250,250));rhs=np.zeros(250);models={}
    history=[];refs={};prev={};clock=Freshness();ids={};groups=defaultdict(list);yearly=defaultdict(list)
    def consume():
        nonlocal prev
        clock.advance()
        d,px,keys,x,_=q[0];year=d[:4]
        z=b.design(x)
        if hasattr(observer,"prehistory"):
            if "20180101"<=d<"20190101":observer.warm(q[0])
            if "20190101"<=d<"20220101":observer.prehistory(q,z@models[year],s.regime(x))
        elif "20210101"<=d<"20220101" and hasattr(observer,"warm"):observer.warm(q[0])
        if d>='20190101':
            raw=z@models[year];m=s.regime(x)
            net=s.realized(q) if len(q)==21 else np.full(len(keys),np.nan)
            if year>='2022':
                if year not in refs:
                    refs[year]=s.build(history,year+'0101',detail=observer is not None)
                    if year=='2026':
                        fixed=json.loads(store.read(s.CACHE,key)['cohorts.json'])
                        assert refs[year]['stats']==fixed['stats']
                        if observer is not None:fixed['counts']=refs[year]['counts']
                        refs[year]=fixed
                ref=refs[year]
                ranks=np.argsort(np.lexsort((-x[:,44],-raw)))+1
                score=np.array([ref['stats'].get(f'{m}-{j}',[np.nan])[0] for j in np.searchsorted(ref['edges'],raw)])
                if observer is not None:
                    observer.observe(q,ref,raw,m,ranks,score)
                else:
                    prior=np.array([prev.get(k,np.nan) for k in keys])
                    prev=dict(zip(keys,score))
                    one=horizon(q,1);five=horizon(q,5)
                    base=np.nanmean(five) if np.isfinite(five).any() else np.nan
                    for i,k in enumerate(keys):
                        v=score[i];p=prior[i];hi=v>=90
                        tags=['all']
                        if ranks[i]<=10:tags.append('top10')
                        if v>=80:tags.append('80')
                        if v>=95:tags.append('95')
                        if hi:
                            tags+=['90','allowed' if m>=3 else 'wait','top90' if ranks[i]<=10 else 'outside']
                            if x[i,20]<0:tags.append('below20')
                            if x[i,20]<0 and x[i,21]<0:tags.append('belowBoth')
                            if clock.first(k):tags.append('fresh')
                        for jump in [10,20,30]:
                            if v-p>=jump:tags.append('jump'+str(jump))
                        if p>=90:
                            tags.append('afterHigh')
                            if not np.isfinite(v):tags.append('gapSample')
                            elif p-v>=10:tags.append('drop10')
                        event=(int(d),ids.setdefault(k,len(ids)),one[i],five[i],100*net[i],five[i]-base)
                        for tag in tags:
                            groups[tag].append(event)
                            if year=='2026' or tag in ('90','all','fresh'):yearly[year,tag].append(event)
            if len(q)==21:history.append((d,q[-1][0],m,raw,net))
        if len(q)==21 and q[-1][0]<'20260101':
            keep,y=b.outcomes(q)
            if keep.sum()>=100:
                a=z[keep];a-=a.mean(0)
                gram[:]+=a.T@a/len(a)
                rhs[:]+=a.T@(y[keep]-y[keep].mean())/len(a)
        q.popleft()
    for f,labels in b.rank_ic.stream(store,key,reader=b.data.frame):
        day=f[0];year=day[:4]
        if year>="2022" and hasattr(observer,"labels"):observer.labels(day,labels)
        if day<'20140101':continue
        if year>='2019' and year not in models:
            models[year]=np.linalg.solve(gram+np.eye(250)*(.03*np.trace(gram)/250),rhs)
        q.append(f)
        if len(q)==21:consume()
    print('END_DATE',q[-1][0])
    while len(q)>1:consume()
    if observer is not None:return observer.finish(q[0])
    report('pool',groups)
    for year in sorted(refs):report(year,{tag:a for (y,tag),a in yearly.items() if y==year})

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('AUDIT_FAILED',type(exc).__name__,[x.lineno for x in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
