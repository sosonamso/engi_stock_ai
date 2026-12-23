"""Fixed design research. Local tensors only. Emit aggregate metrics only."""
import numpy as np
from m_vision_input import transform
from time import monotonic

def label(b,cut):
    out=np.full(3,-1,int)
    op=b[1,2]
    if (b[1,0]!=b[0,0] or b[1,1]!=b[0,1] or b[1,3]==b[1,4]
        or not .72<op/b[0,5]<=1.28):return out,0
    for age,r in enumerate(b[1:61],1):
        if r[0]!=b[0,0] or r[1]!=b[0,1] or not np.all(r[2:7]>0):break
        for k,(pct,horizon) in enumerate([(130,20),(150,60),(200,60)]):
            if out[k]!=-1:continue
            if r[3]*100>=pct*op:out[k]=0
            elif r[5]*100<=cut*op:out[k]=1
            elif age==horizon:out[k]=2
        if out.min()>=0:break
    return out,1

def prepare():
    meta=np.load('shape-index.npz')
    ds=meta['dates']
    b=np.load('shape-bars.npy',mmap_mode='r')
    rng=np.random.default_rng(20261223)
    paths=[];X=[];Y=[];days=[];fills=[];clip=0
    last=np.full(len(b),-1000)
    for start,end,N in [(20161212,20221231,300),(20230101,20241231,100),(20250101,20261211,100)]:
        ix=np.where((ds[:-60]>=start)&(ds[60:]<=end)&~np.isin(ds[:-60],[20261124,20240603,20210518,20210924]))[0]
        for chunk in np.array_split(ix,N):
            t=int(rng.choice(chunk))
            today=b[:,t]
            ids=np.where((today[:,5]>=1000)&(today[:,0]==b[:,t-118,0])&
                         (today[:,1]==b[:,t-118,1])&(t-last>20)&(np.arange(len(b))!=int(meta['bench'])))[0]
            chosen=[]
            for s in rng.permutation(ids):
                z=b[s,t-118:t+1]
                q=z[:,2:7]
                if not np.all(q>0) or not np.all(z[:,:2]==today[s,:2]) or (q[-20:,3]*q[-20:,4]).mean()<2e9:continue
                chosen.append(s)
                if len(chosen)==20:break
            if len(chosen)!=20:raise ValueError('Insufficient eligible population')
            for s in chosen:
                last[s]=t
                f,p,_,m=transform(b[s,t-118:t+1,2:7])
                X.append(f);clip+=m['volume_clips']
                path=b[s,t:t+61]
                paths.append(path[:22].copy())
                a,fill=label(path,90)
                Y.append([a,label(path,88)[0]]);days.append(t);fills.append(fill)
        print('PANEL',end,len(X),sum(fills),clip,flush=True)
    return np.array(X),np.array(Y),np.array(days),np.array(paths)

def ap(y,p):
    order=np.argsort(-p,kind='stable')
    a=(y[order]==0).astype(float)
    end=np.r_[np.diff(p[order])!=0,True]
    tp=a.cumsum()[end]
    return (np.diff(np.r_[0,tp])*tp/np.arange(1,len(y)+1)[end]).sum()/max(1,a.sum())

def fit(data,dim,ma,seed,epochs=5):
    import jax
    import jax.numpy as j
    from jax import lax
    raw,labels=data
    y=labels[:,0]
    gen=np.random.default_rng(seed)
    if dim==1:
        spec=[((5,),(1,),16),((3,),(2,),32),((3,),(2,),40),((3,),(2,),48)]
        fmt=('NWC','WIO','NWC');ch=9
    else:
        spec=[((3,5),(2,5),8),((3,3),(2,2),16),((3,3),(2,2),24),((3,3),(2,2),32)]
        fmt=('NHWC','HWIO','NHWC');ch=7
    def init(size):
        return (j.asarray(gen.normal(0,np.sqrt(2/np.prod(size[:-1])),size).astype('f')),j.zeros(size[-1]))
    weights=[]
    for kernel,stride,n in spec:
        weights.append(init(kernel+(ch,n)));ch=n
    weights.append(init((2*ch,9)))
    def forward(w,x):
        for (_,stride,_),(k,b) in zip(spec,w):
            x=jax.nn.relu(lax.conv_general_dilated(x,k,stride,'SAME',dimension_numbers=fmt)+b)
        if dim==2:x=x.mean(1)
        return (j.concatenate([x.mean(1),x[:,-1]],1)@w[-1][0]+w[-1][1]).reshape(-1,3,3)
    def loss(w,x,r):
        mask=(r>=0)*j.array([.6,.3,.1])
        ll=jax.nn.log_softmax(forward(w,x),axis=-1)
        return -(jax.nn.one_hot(r,3)*ll*mask[:,:,None]).sum()/j.maximum(mask.sum(),1.)
    tree=jax.tree.map
    @jax.jit
    def step(w,m,v,t,x,r):
        g=jax.grad(loss)(w,x,r)
        m=tree(lambda a,b:.9*a+.1*b,m,g)
        v=tree(lambda a,b:.999*a+.001*b*b,v,g)
        w=tree(lambda a,b,c:a-.001*(b/(1-.9**t)/(j.sqrt(c/(1-.999**t))+1e-8)+.0001*a),w,m,v)
        return w,m,v
    predict=jax.jit(lambda w,x:jax.nn.softmax(forward(w,x),-1))
    def batch(idx):
        x=raw[idx]
        if not ma:x[...,-4:]=0
        return x
    def evaluate(w,lo,hi):
        p=np.concatenate([np.asarray(predict(w,batch(np.arange(i,i+32).clip(max=hi-1)))) for i in range(lo,hi,32)])[:hi-lo]
        assert np.isfinite(p).all()
        return p
    m=v=tree(j.zeros_like,weights)
    train=np.flatnonzero(y[:6000,0]>=0)
    best=-1;count=0
    for ep in range(epochs):
        ids=gen.permutation(train)
        for i in range(0,len(ids),32):
            idx=ids[i:i+32]
            r=np.full((32,3),-1,np.int32);r[:len(idx)]=y[idx]
            count+=1
            weights,m,v=step(weights,m,v,count,batch(np.resize(idx,32)),r)
        pred=evaluate(weights,6000,8000)
        val=y[6000:8000,0];ok=val>=0
        metric=ap(val[ok],pred[ok,0,0])
        if metric>best:best=metric;chosen=weights;epoch=ep+1
    return evaluate(chosen,6000,len(raw)),epoch,best

def prior_m():
    import m_candidates as m
    ds=np.load('shape-index.npz')['dates']
    bars=np.load('shape-bars.npy',mmap_mode='r')
    features=[];paths=[];years=[]
    for sid in range(len(bars)):
        v=bars[sid]
        last=-100
        for t in np.flatnonzero((ds>=20250101)&(v[:,7]==1)&(v[:,5]>=1000)):
            if t+21>=len(ds) or t-last<=20 or ds[t] in (20261124,):continue
            w=v[t-266:t+1]
            if w[-252,0]!=w[-1,0] or w[-252,1]!=w[-1,1]:continue
            c=w[:,5]
            if not m.trend(c):continue
            bad=np.flatnonzero((w[:,0]!=w[-1,0])|(w[:,1]!=w[-1,1]))
            if len(bad):w=w[bad[-1]+1:];c=w[:,5]
            if not m.first_cup(c):continue
            f=m.features(c,w[:,3],w[:,4],w[:,6])
            if f is None or m.scores(f)[0]<m.UP_CUT:continue
            features.append(transform(w[-119:,2:7])[0])
            paths.append(v[t:t+22].copy());years.append(ds[t]//10000)
            last=t
    print('MSIZE',len(years))
    return np.asarray(features).reshape(-1,60,9),np.asarray(paths),np.asarray(years)

def trade(z):
    y,fill=label(z,90)
    if not fill or y[0]<0:return -1,np.nan
    p=z[1,2]
    for i in range(1,21):
        if z[i,3]*100>=130*p:return 0,29.6
        if z[i,5]*100<=90*p:
            r=z[i+1]
            if r[0]!=z[0,0] or r[1]!=z[0,1] or not r[6]>0 or r[3]==r[4]:return 1,np.nan
            return 1,100*(r[2]/p-1)-.4
    return 2,100*(z[20,5]/p-1)-.4

def summary(tag,mask,r,total):
    y,x=r[mask].T
    a=x[np.isfinite(x)]
    print('ROW',tag,len(x),*(int(sum(y==k)) for k in [0,1,2]),len(a),
          *np.round([a.mean() if len(a) else 0,a.sum()/max(1,total),np.median(a) if len(a) else 0],4))

def score(p):
    u,d=p[:,:2].T
    return dict(up=u,safe=-d,spread=u-d,ev=3*u-d)

def learn(x):
    # Predict a masked 5-session block of OHLCV using local temporal convolutions.
    import jax
    import jax.numpy as j
    rng=np.random.default_rng(117)
    def init(k,a,b):return j.array(rng.normal(0,(1/(a*k))**.5,(k,a,b)),dtype=j.float32)
    w=[init(7,6,16),init(7,16,12),init(5,12,5)]
    def enc(a,b):
        return jax.lax.conv_general_dilated(a,b,(1,),'SAME',dimension_numbers=('NWC','WIO','NWC'))
    def hidden(w,x):
        return j.tanh(enc(j.tanh(enc(x,w[0])),w[1]))
    def loss(w,x,m):
        out=enc(hidden(w,j.concatenate((x*(1-m),m),2)),w[2])
        return (((out-x)**2)*m).sum()/(m.sum()*5)
    @jax.jit
    def step(w,b,m):
        g=jax.grad(loss)(w,b,m)
        return [a-.008*j.clip(d,-1,1) for a,d in zip(w,g)]
    x=x[:,:,:5]
    x=(x-x[:6000].mean((0,1)))/x[:6000].std((0,1))
    for _ in range(5):
        for ids in rng.permutation(6000).reshape(-1,48):
            m=np.repeat(rng.random((48,12,1))<.25,5,1).astype('f')
            w=step(w,x[ids],m)
    z=np.asarray(hidden(w,j.array(np.concatenate([x,np.zeros_like(x[:,:,:1])],2))))
    z=z.reshape(len(x),12,5,12).mean(2).reshape(len(x),-1)
    z=(z-z[:6000].mean(0))/np.maximum(z[:6000].std(0),.01)
    c=z[rng.choice(6000,6,replace=False)]
    for _ in range(40):
        k=(2*z@c.T-(c*c).sum(1)).argmax(1)
        c=np.array([z[:6000][k[:6000]==i].mean(0) for i in range(6)])
    return k

def main():
    x,y,days,paths=prepare()
    mx,mp,yr=prior_m()
    full=np.concatenate([x,mx])
    pred=np.mean([fit((full,y),1,True,s)[0] for s in (13,37,53)],axis=0)[:,0]
    valid=score(pred[:2000])
    test=score(pred[2000:4000])
    ms=score(pred[4000:])
    r=np.array([trade(z) for z in paths[8000:]])
    mr=np.array([trade(z) for z in mp]).reshape(-1,2)
    summary('base',np.ones(2000,bool),r,2000)
    for key,val in test.items():
        sel=np.zeros((100,20),bool)
        sel[np.arange(100)[:,None],np.argsort(-val.reshape(100,20),kind='stable')[:,:2]]=True
        for q in [0,90,95]:
            floor=np.percentile(valid[key],q) if q else -np.inf
            mask=sel.ravel()&(val>=floor)
            print('CASH',key,q,100-mask.reshape(100,20).any(1).sum())
            summary(key+str(q),mask,r,200)
    for year in (0,2026):
        use=yr==year if year else yr>0
        summary('M'+str(year),use,mr,use.sum())
        for key,val in ms.items():
            for q in [25,50,75]:
                keep=use&(val>=np.percentile(valid[key],q))
                if keep.sum()>=5:summary('M'+str(year)+key+str(q),keep,mr,use.sum())
    k=learn(x)
    for i in range(6):
        tr=x[:6000][k[:6000]==i]
        if len(tr)<30:continue
        template=tr[:,:,[3,4]].reshape(len(tr),12,5,2).mean((0,2))
        print('CENTER',i,len(tr),np.round(template.T,4).tolist())
        summary('K'+str(i),k[8000:]==i,r,2000)
        a=y[8000:,0][k[8000:]==i]
        print('TAIL',i,[(int((v==0).sum()),int((v>=0).sum())) for v in a.T])
    print('DONE')

if __name__=='__main__':main()
