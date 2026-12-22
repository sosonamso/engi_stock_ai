"""Aggregate only. Run after investor_panel.py panel and flow, in the same directory."""
import numpy as np
import csv
from collections import Counter

def load_flow(path,codes,dates):
    where={d:i for i,d in enumerate(dates)}
    counts=Counter(codes)
    ids={c:j for j,c in enumerate(codes) if counts[c]==1}
    a=np.full((len(dates),len(codes),3),np.nan)
    total=0
    with open(path,encoding='utf-8-sig') as f:
        r=csv.reader(f)
        for c,d,v,x,y,_ in r:
            if c=="ticker": continue
            total+=1
            if c not in ids or d not in where: continue
            row=a[where[d],ids[c]]
            if np.isfinite(row[0]): raise ValueError('duplicate')
            if int(v)>0: row[:]=int(v),int(x),int(y)
    print('rows',total,'mapped',int(np.isfinite(a[:,:,0]).sum()))
    return a

def samples(z,b,a):
    # D close to 20 forward trading closes. Flows end D-1.
    days,ptr,ids=z['dates'],z['ptr'],z['sid']
    X=[]
    for i in range(60,len(days)-20):
        s=ids[ptr[i]:ptr[i+1]]
        p=b[i-60:i+21,s,:]
        good=(np.isfinite(p[:,:,:3]).all((0,2)) & (p[:,:,0]==p[60,:,0]).all(0)
              & (p[:,:,2]>0).all(0))
        f=a[i-60:i,s,:]
        good &= np.isfinite(f).all((0,2))
        if not good.any():continue
        px=p[:,good,2]
        ret=px[61:]/px[60]-1
        u=[np.max(ret,axis=0),np.min(ret,axis=0),px[60]/px[40]-1]
        for w in (5,10,20,60):
            vol,x,y=f[-w:,good].sum(0).T
            u.extend([100*x/vol,100*y/vol,100*(x+y)/vol])
        X.append((days[i],s[good],np.stack(u,axis=1)))
    return X

def summarize(X):
    for year in ['all']+sorted(set(d[:4] for d,_,_ in X)):
        subset=[(d,s,r) for d,s,r in X if year=='all' or d[:4]==year]
        v=np.vstack([r for d,s,r in subset])
        print('COVER',year,subset[0][0],subset[-1][0],len(subset),len(np.unique(np.concatenate([s for _,s,_ in subset]))))
        for j,w in enumerate((5,10,20,60)):
            for sign in (1,-1):
                r=v[v[:,5+j*3]*sign>0]
                if len(r)>=10:
                    print('RATE',year,w,sign,len(r),*[int((r[:,0]>=t-1e-10).sum()) for t in (.30,.50,1.)],int((r[:,1]<=-.10+1e-10).sum()))
        for threshold in (.30,.50,1.):
            # Same date and prior 20-session return bucket. Controls never reach 30%.
            pairs=[]
            for d,s,r in subset:
                bins=np.digitize(r[:,2],[-.2,-.1,0,.1,.2,.4])
                for k in np.unique(bins[r[:,0]>=threshold-1e-10]):
                    win=r[(bins==k)&(r[:,0]>=threshold-1e-10)]
                    ctrl=r[(bins==k)&(r[:,0]<.30-1e-10)]
                    if len(ctrl)>=3:
                        pairs.append(np.hstack([win,np.tile(np.median(ctrl,0),(len(win),1))]))
            n=int((v[:,0]>=threshold-1e-10).sum())
            print(year,threshold,'observations',len(v),'hits',n,'matched',sum(map(len,pairs)))
            if sum(map(len,pairs))<10:continue
            m=np.vstack(pairs)
            for j,w in enumerate((5,10,20,60)):
                k=3+3*j
                print('median pp foreign institution combined vs matched',w,
                      np.round(np.median(m[:,k:k+3],0),3).tolist(),
                      np.round(np.median(m[:,k+15:k+18],0),3).tolist())
            print('P(hit) by 5d combined flow direction, count and percent',
                  [(len(y),round(100*np.mean(y[:,0]>=threshold-1e-10),4)) for y in
                   (v[v[:,5]>0],v[v[:,5]<0]) if len(y)>=10])

if __name__=='__main__':
    with np.load('inv-features.npz',allow_pickle=False) as z:
        inp={k:z[k] for k in ('codes','dates','sid','ptr')}
    a=load_flow('inv-flow.csv',inp['codes'],inp['dates'])
    x=samples(inp,np.load('inv-bars.npy',mmap_mode='r'),a)
    if not x:raise ValueError('coverage')
    summarize(x)
