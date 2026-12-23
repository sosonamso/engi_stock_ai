"""Private KRX inputs, aggregate diagnostics only. No changes to daily scans."""
import csv
import io
import os
import sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

K = 6
COLS = 'r5 r20 r60 sd20 squeeze vol5 turnover closepos distance upvol'.split()
START, CUT, END = 20161212, 20230101, 20261211


def extract():
    import clean, rank_ic
    from vault import Draft
    ids, chunks, dates = {}, [], []

    def rows(day, payload, arr):
        if day < '20151001' or int(day)>END:
            return
        dates.append(int(day))
        reader = csv.reader(io.StringIO(payload.decode()))
        if next(reader) != clean.COLUMNS:
            raise ValueError('schema')
        today = []
        for r in reader:
            if r[12] != 'OK' or (r[13] not in clean.COMMON and r[2] != '069500'):
                continue
            k = (int(r[1]=='KOSDAQ'), r[2])
            today.append((ids.setdefault(k,len(ids)), int(r[16]),float(r[17]),
                          *map(int,r[4:9]), int(r[-1])))
        return np.array(today,dtype=float)

    for daypack in rank_ic.stream(Draft(),os.environ['KRX_TOKEN'].strip(),reader=rows):
        if daypack is not None:
            chunks.append(daypack)
    if len(chunks)!=len(dates) or dates[-1]!=END or dates!=sorted(set(dates)):
        raise ValueError('calendar')
    bars=np.full((len(ids),len(dates),8),np.nan)
    for i,r in enumerate(chunks):
        bars[r[:,0].astype(int),i]=r[:,1:]
    np.save('shape-bars.npy',bars)
    np.savez('shape-index.npz',dates=dates,market=[k[0] for k in ids],
             bench=ids.get((0,'069500'),-1))
    print('ARCHIVE',len(dates),len(ids),flush=True)


def make(v,dates):
    seg,f,o,h,l,c,vol,eligible=v.T
    adj=c*f
    i=np.flatnonzero((dates>=START)&(np.arange(len(c))>=60)&(np.arange(len(c))<len(c)-20))
    i=i[(seg[i]==seg[i-60])&(c[i]>0)]
    if not len(i):return
    def window(x,n,offset=0):
        return windows(x,n)[i-n+1-offset]
    path=window(adj,61)
    if not np.isfinite(path).all():raise ValueError('continuity')
    ret=np.diff(np.log(path),axis=1)
    shape=np.log(path[:,1:]).reshape(-1,12,5).mean(2)
    shape-=shape.mean(1,keepdims=True)
    shape/=np.maximum(shape.std(1,keepdims=True),1e-6)
    x=window(vol/f,40)
    amount=window(c*vol,20)
    sd=ret[:,-20:].std(1)
    feat=np.column_stack([100*(adj[i]/adj[i-n]-1) for n in (5,20,60)]+[
        100*sd,ret[:,-5:].std(1)/np.maximum(sd,1e-6),
        x[:,-5:].mean(1)/x[:,:-5].mean(1),np.log10(amount.mean(1)),
        (c[i]-l[i])/np.maximum(h[i]-l[i],1),
        100*(adj[i]/path[:,:-1].max(1)-1),
        ((ret[:,-20:]>0)*x[:,-20:]).sum(1)/x[:,-20:].sum(1)])
    def peak(n):
        j=np.minimum(i+n,len(c)-1)
        a=windows(adj,n)[np.minimum(i+1,len(c)-n)].max(1)
        return np.where((j==i+n)&(seg[j]==seg[i]),a/adj[i]-1,np.nan)
    a,b=peak(20),peak(60)
    ok=(eligible[i]==1)&(c[i]>=1000)
    return i,shape,feat,a,b,ok


def assign(x,centers):
    return (2*x@centers.T-(centers**2).sum(1)).argmax(1)


def fit(x):
    rng=np.random.default_rng(53)
    best=np.inf
    for _ in range(8):
        centers=x[rng.choice(len(x),K,replace=False)].copy()
        for step in range(60):
            label=assign(x,centers)
            new=np.stack([x[label==k].mean(0) if (label==k).any() else centers[k] for k in range(K)])
            if np.allclose(new,centers):break
            centers=new
        cost=((x-centers[assign(x,centers)])**2).sum()
        if cost<best:
            best=cost
            chosen=centers.copy()
    return chosen[np.argsort(chosen[:,-1]-chosen[:,0])]


def spaced(idx,sid,day,gap=60):
    last={}
    for i in idx:
        k=sid[i]
        if day[i]-last.get(k,-1000)>gap:
            last[k]=day[i]
            yield i


def match(cases,fails,group,shape,feat):
    # With replacement. At least 0.8 shape correlation for nonflat curves.
    order=fails[np.argsort(group[fails])]
    g=group[order]
    left,right=np.searchsorted(g,group[cases]),np.searchsorted(g,group[cases],'right')
    pairs=[]
    for i,a,b in zip(cases,left,right):
        js=order[a:b]
        if not len(js):continue
        delta=np.abs(feat[js,6]-feat[i,6])
        sim=shape[js]@shape[i]/12
        d=np.where((delta<=np.log10(3))&(sim>=.8),1-sim+.1*delta,np.inf)
        if np.isfinite(d.min()):pairs.append((i,js[d.argmin()]))
    return np.asarray(pairs,dtype=int).reshape(-1,2)


def report(label,pairs,cluster,feat):
    print('PAIRS',label,len(pairs),'distinct controls',len(np.unique(pairs[:,1])))
    for k in range(-1,K):
        u=pairs if k<0 else pairs[cluster[pairs[:,0]]==k]
        if len(u)<20:continue
        w,l=feat[u[:,0]],feat[u[:,1]]
        print('DIFF',label,k,len(u),*[np.round(z,3).tolist() for z in
              (np.median(w,0),np.median(l,0),((w>l)+.5*(w==l)).mean(0))])


def manage(v):
    # Entry fixed on first bar after D. Half at +30%, rest after a close below SMA60.
    # Never mark a missing quote as an executable exit.
    opening=v[60,2]
    take=0.
    pending=False
    weak=False
    last=v[59,5]
    for i in range(60,len(v)):
        seg,f,op,hi,lo,c,vol,_=v[i]
        if seg!=v[59,0] or f!=v[59,1] or not vol>0:
            return .7*last, take, 1
        age=i-59
        locked=hi==lo and hi<=.72*last
        last=c
        if pending:
            if locked:continue
            return op,take,0
        if not take:
            if not locked and hi>=1.3*opening:
                take=max(op,1.3*opening)
            else:
                if age==3:weak=c<=opening
                if age>=20:
                    if locked:pending=True
                    else:return c,0.,0
                elif c<=.9*opening or (age==5 and weak and c<=opening):
                    pending=True
                continue
        pending=c<v[i-59:i+1,5].mean()
    return last,take,2


def main():
    import m_candidates as m
    z=np.load('shape-index.npz')
    dates,market,bench=z['dates'],z['market'],int(z['bench'])
    bars=np.load('shape-bars.npy',mmap_mode='r')
    parts=[]
    for s,v in enumerate(bars):
        if s==bench:continue
        x=make(v,dates)
        if x is not None:
            i,sh,ft,a,b,ok=x
            parts.append(np.column_stack((np.full(len(i),s),i,sh,ft,a,b,ok)).astype('f'))
    data=np.vstack(parts)
    del parts
    sid,day=data[:,0].astype(int),data[:,1].astype(int)
    shape,feat=data[:,2:14],data[:,14:24]
    a,b,ok=data[:,24],data[:,25],data[:,26]>0
    valid=np.isfinite(a)&np.isfinite(b)
    win=(a>=.3)|(b>=1.)
    train=valid&(day+60<np.searchsorted(dates,CUT))
    test=valid&(dates[day]>=CUT)
    print('SAMPLE',len(np.unique(sid)),len(a),int(np.isfinite(a).sum()),valid.sum(),dates[day].min(),dates[day[valid]].max(),train.sum(),test.sum(),flush=True)
    def events(mask):
        return np.fromiter(spaced(np.flatnonzero(mask),sid,day),int)
    cases=events(train&win)
    centers=fit(shape[cases])
    cl=assign(shape,centers)
    for k in range(K):
        print('CENTER',k,np.round(centers[k],2).tolist())
    for label,mask in [('FULL',valid),('TRAIN',train),('TEST',test)]:
        idx=events(mask&win)
        for k in range(-1,K):
            v=mask if k<0 else mask&(cl==k)
            j=idx if k<0 else idx[cl[idx]==k]
            if v.sum()<20:continue
            print('SHAPE',label,k,v.sum(),len(j),*[int((x[v]>=cut).sum()) for x,cut in
                  [(a,.30),(a,.50),(a,1.),(b,1.),(b,2.)]],
                  np.round(np.median(feat[j,:3],axis=0),2).tolist() if len(j)>=10 else [])
    for n,peak,cut in [(20,a,.3),(20,a,.5),(20,a,1.),(60,b,1.),(60,b,2.)]:
        idx=np.fromiter(spaced(np.flatnonzero(peak>=cut),sid,day,n),int)
        print('EVENT',n,cut,int((peak>=cut).sum()),len(idx),len(np.unique(sid[idx])))
    group=(day*2+market[sid])*K+cl
    print('FEATURES',COLS)
    for name,mask in [('TRAIN',train),('TEST',test)]:
        pairs=match(events(mask&win),np.flatnonzero(mask&~win),group,shape,feat)
        report(name,pairs,cl,feat)
        if name=='TRAIN':
            # Signed paired ranks. Clip scale, use no future labels for the test score.
            ref=feat[train]
            med=np.median(ref,0)
            scale=np.maximum(np.percentile(ref,75,axis=0)-np.percentile(ref,25,axis=0),.01)
            w=np.stack([np.sign(feat[p[:,0]]-feat[p[:,1]]).mean(0) for k in range(K)
                        for p in [pairs[cl[pairs[:,0]]==k]]])
            w[:,6]=0
            score=np.zeros(len(day))
            for k in range(K):
                loc=cl==k
                score[loc]=np.clip((feat[loc]-med)/scale,-3,3)@w[k]
            cuts=np.array([np.percentile(score[train&ok&(cl==k)],70) for k in range(K)])
            strong=score>=cuts[cl]
            print('WEIGHTS',np.round(w,3).tolist(),flush=True)
    # Evaluation signals selected before looking at future coverage, including breaks.
    base=np.flatnonzero(ok&((dates[day]>=CUT)|(train&(cl==K-1))))
    old=np.zeros(len(day),bool)
    short=old.copy()
    bc=bars[bench,:,5] if bench>=0 else None
    print('BENCHMARK','present' if bench>=0 else 'missing')
    print('PARAMS',med.tolist(),scale.tolist(),cuts.tolist(),w.tolist(),centers.tolist(),flush=True)
    for j in base:
        t=day[j]
        if t<251:continue
        if bc is not None and np.isfinite(bc[t-59:t+1]).all() and (bc[t]<.85*bc[t-19] or bc[t]<.90*bc[t-59]):continue
        v=bars[sid[j],max(t-266,0):t+1]
        if v[-252,0]!=v[-1,0] or v[-252,1]!=v[-1,1]:continue
        c=v[:,5]
        if not m.trend(c):continue
        prior=c[-21:-1]
        dd=1-(prior/np.maximum.accumulate(prior)).min()
        short[j]=(prior.max()<c[-1]<=prior.max()*1.05 and .10<=dd<=.25 and prior.argmax()<=15)
        if dates[t]>=CUT and m.first_cup(c):
            x=m.features(c,v[:,3],v[:,4],v[:,6])
            old[j]=x is not None and m.scores(x)[0]>=m.UP_CUT
    for yr in [0,2023,2024,2025,2026]:
        pop=test&ok
        if yr:pop=pop&(dates[day]//10000==yr)
        for name,sub in [('all',pop),('top',pop&strong),('rest',pop&~strong)]:
            print('LIFT',yr,name,sub.sum(),(a[sub]>=.3).sum(),(a[sub]>=.5).sum(),(b[sub]>=1).sum())
    # A separate conditional fit avoids applying rebound scores to breakout entries.
    fast=short&(cl==K-1)
    training=[]
    for j in spaced(np.flatnonzero(fast&train),sid,day,20):
        t=day[j]
        zbar=bars[sid[j],t-59:t+21]
        if zbar[60,3]==zbar[60,4] or not .72<zbar[60,2]/zbar[59,5]<=1.28:continue
        px,take,flag=manage(zbar)
        training.append((j,int(take>0),int(not take and px<=.9*zbar[60,2])))
    ref=np.asarray(training,int)
    if len(ref)<30:
        print('Insufficient training events')
        return
    ix=ref[:,0]
    f=feat[ix].astype(float)
    center=f.mean(0)
    scl=np.maximum(f.std(0),.01)
    zf=np.clip((f-center)/scl,-3,3)
    beta=np.linalg.solve(zf.T@zf+.2*len(ix)*np.eye(f.shape[1]),zf.T@(ref[:,1:]-ref[:,1:].mean(0)))
    utility=beta[:,0]-beta[:,1]
    cutoff=np.percentile(zf@utility,70)
    select=np.zeros(len(day),bool)
    select[fast]=np.clip((feat[fast]-center)/scl,-3,3)@utility>=cutoff
    print('CONDITIONAL',len(ix),ref[:,1:].sum(0).tolist(),center.tolist(),scl.tolist(),beta.tolist(),float(cutoff))
    short &= dates[day]>=CUT
    fast &= dates[day]>=CUT
    select &= dates[day]>=CUT
    # 2026 frozen M reference is retrospective; its parameters used 2023-25.
    for name,mask in [('M',old),('B',short),('S',short&strong),('Mplus',old|(short&strong)),('Mscore',old&strong),
                      ('fast',fast),('conditional',select),('plusFast',old|fast),
                      ('plusConditional',old|select)]:
        rows=[]
        feature_rows=[]
        for j in spaced(np.flatnonzero(mask),sid,day,20):
            t=day[j]
            v=bars[sid[j],t:t+21]
            if v[1,0]!=v[0,0] or not .72<v[1,2]*v[1,1]/(v[0,5]*v[0,1])<=1.28 or v[1,3]==v[1,4]:continue
            p=v[1,2]*v[1,1]
            ret=v[1:,5]*v[1:,1]/p-1
            if v[20,0]!=v[0,0]:ret[~np.isfinite(ret)|(v[1:,0]!=v[0,0])]=-.30
            exit_price,take,flag=manage(bars[sid[j],t-59:])
            managed=100*((.5*(exit_price+take) if take else exit_price)/v[1,2]-1)-.4
            feature_rows.append(feat[j])
            rows.append((dates[t]//10000,ret.max()>=.30,ret.min()<=-.10,ret[-1]*100-.4,v[-1,0]!=v[0,0],managed,int(take>0),flag))
        if not rows:continue
        r=np.array(rows)
        if name in ('fast','conditional'):
            for g in (0,1):
                sub=np.array(feature_rows)[r[:,6]==g]
                if len(sub)>=10:
                    print('BREAKOUT',name,g,len(sub),np.median(sub,0).tolist())
        for year in [0,2023,2024,2025,2026]:
            q=r if not year else r[r[:,0]==year]
            if len(q)<10:continue
            u=q[:,5]
            print('EXIT',name,year,len(u),int(q[:,6].sum()),int((u>0).sum()),
                  *np.round([u.mean(),np.median(u),u[u>0].mean()/abs(u[u<0].mean()),np.sort(u)[:-2].mean()],3),
                  int((q[:,7]==1).sum()),int((q[:,7]==2).sum()),flush=True)
            u=q[:,3]
            print('MODEL',name,year,len(u),int(q[:,1].sum()),int(q[:,2].sum()),int((u>0).sum()),
                  *np.round([u.mean(),np.median(u),u[u>0].mean()/abs(u[u<0].mean()),np.sort(u)[:-2].mean()],3),
                  int(q[:,4].sum()),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='extract':
        extract()
    else:
        main()
