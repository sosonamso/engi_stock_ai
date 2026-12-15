"""Anonymous offline target study. No publication of price or order data."""
from collections import deque, defaultdict
import os, traceback
import numpy as np
from rebound import b, emit
from b_flow_size import run, END
from regime_mix import difference

def events(q,stop):
    _,px,keys,_,_=q[0]
    path=np.full((len(keys),20,4),np.nan)
    for i,k in enumerate(keys):
        for j in range(1,21):
            p=q[j][1].get(k)
            if not p or p[0]!=px[k][0]:break
            path[i,j-1]=p[1:5]
    entry=path[:,0,0].copy()
    ok=(entry>0)&(entry<=1.28*np.array([px[k][2] for k in keys]))
    path/=entry[:,None,None]
    close,high=path[:,:,1],path[:,:,2]
    def first(mask):
        return np.where(mask.any(1),mask.argmax(1)+1,21)
    cut=first(close<=1-stop[:,None]+1e-10)
    t=first(high>=1.3-1e-10)
    u=first(high>=1.15-1e-10)
    win=(t<=20)&(t<=cut)
    full=np.isfinite(close[:,-1])
    labels=np.column_stack([ok,t<=20,win,close[:,-1]>=1.3-1e-10,full,full&win,
                            (u<=20)&(u<=cut),win*t,win&(t<=5),win&(t<=10),
                            (cut<t)&(cut<20),full&(close[:,-1]<1)])
    return labels*ok[:,None]

def accounts(rows):
    for group,start,end in [('early','2019','2022'),('main','2022','2027'),('mid','2022','2026'),
                            ('stress','2022','2027')]+[(str(i),str(i),str(i+1)) for i in range(2019,2027)]:
        sample=[r for r in rows if start<=r[0]<end]
        for mode in rows[0][2]:
            cases=[(d,p,m[mode],{}) for d,p,m in sample]
            v,y,_=run(cases,10,slip=.002 if group=='stress' else .0005)
            if mode=='B':base=y
            emit('acct',group,mode,values=v+difference(y,base))

def main():
    store=b.Draft();key=os.environ['KRX_TOKEN'].strip()
    q=deque();rows=[];models={}
    # Original B, additional early observations, and a separate hit classifier.
    g=np.zeros((3,250,250));r=np.zeros((3,250))
    counts=defaultdict(lambda:np.zeros(12))
    profiles=defaultdict(lambda:np.zeros((50,8)))
    years=defaultdict(lambda:[0]*8)
    def consume():
        d,px,keys,x,_=q[0];year=d[:4]
        if len(keys)<2:
            assert year<'2019'
            q.popleft();return
        z=b.design(x);rank=z[:,:50]
        stop=np.clip(2*x[:,32],.04,.12)
        groups={'all':slice(None)}
        allow=(x[:,20]>0).mean()>=.5
        groups['allow' if allow else 'wait']=slice(None)
        if year>='2019':
            raw,extended,score=(z@w for w in models[year])
            def top(signal):
                return np.lexsort((-x[:,44],-signal))[:10] if allow else np.array([],int)
            a=top(raw);h=top(score);e=top(extended)
            strong=score>=np.quantile(score,.8)
            rerank=a[np.argsort(-score[a],kind='stable')]
            groups.update(B=a,high=a[strong[a]],other=a[~strong[a]],hunt=h,extended=e)
            def orders(ix,val):
                return [(keys[i],stop[i],val if np.isscalar(val) else val[i]) for i in ix]
            rows.append((d,px,dict(B=orders(a,1.15),longB=orders(e,1.15),B20=orders(a,1.2),
                        B30=orders(a,1.30),flex=orders(a,np.where(strong,1.30,1.15)),
                        reorder=orders(rerank,1.15),hunt30=orders(h,1.3),hunt15=orders(h,1.15),
                        low15=orders(a[~strong[a]],1.15),high30=orders(a[strong[a]],1.3))))
        if len(q)==21:
            lab=events(q,stop)
            for tag,idx in groups.items():counts[year,tag]+=lab[idx].sum(0)
            valid=lab[:,0].astype(bool);win=lab[:,2].astype(bool)
            for tag,idx in [('all',slice(None))]+([('B',a)] if year>='2019' else []):
                v=rank[idx];good=win[idx];ok=valid[idx];bad=ok&~good
                hi=v>=.6;lo=v<=-.6
                profiles[year,tag]+=np.column_stack([hi[ok].sum(0),hi[good].sum(0),lo[ok].sum(0),
                    lo[good].sum(0),v[good].sum(0),v[bad].sum(0),np.full(50,good.sum()),np.full(50,bad.sum())])
            if q[-1][0]<'20260101':
                def fit(i,mask,y):
                    if mask.sum()<100:return
                    u=z[mask];u-=u.mean(0)
                    g[i]+=u.T@u/len(u)
                    r[i]+=u.T@(y[mask]-y[mask].mean())/len(u)
                keep,y=b.outcomes(q)
                fit(int(year<'2014'),keep,y)
                fit(2,valid,win)
        q.popleft()
    for f,_ in b.rank_ic.stream(store,key,reader=b.data.frame):
        day=f[0];year=day[:4]
        if day>END:continue
        c=years[year];c[0]+=1;c[1]+=len(f[1]);c[2]+=len(f[2])
        c[3]=c[3] or int(day);c[4]=int(day)
        if f[2]:c[5]=c[5] or int(day)
        complete=np.isfinite(f[3]).all(axis=1)
        if not complete.all():
            assert year<"2014"
            f=(day,f[1],[k for k,v in zip(f[2],complete) if v],f[3][complete],f[4][complete])
        if len(f[2])>=2:
            c[6]+=len(f[2]);c[7]=c[7] or int(day)
        if year>='2019' and year not in models:
            def solve(a,v):
                return np.linalg.solve(a+np.eye(250)*(.03*np.trace(a)/250),v)
            models[year]=[solve(g[0],r[0]),solve(g[0]+g[1],r[0]+r[1]),solve(g[2],r[2])]
        q.append(f)
        if len(q)==21:consume()
    assert q[-1][0]==END
    while len(q)>1:consume()
    rows.append((END,q[0][1],{k:[] for k in rows[0][2]}))
    for yr,c in years.items():emit('coverage',yr,values=c)
    for (yr,t),c in counts.items():emit('hits',yr,t,values=c)
    for (yr,t),c in profiles.items():emit('features',yr,t,values=c.ravel())
    accounts(rows)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('T30_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
