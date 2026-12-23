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
    X=[];I=[];Y=[];days=[];fills=[];clip=0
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
                X.append(f);I.append(np.packbits(p));clip+=m['volume_clips']
                path=b[s,t:t+61]
                a,fill=label(path,90)
                Y.append([a,label(path,88)[0]]);days.append(t);fills.append(fill)
        print('PANEL',end,len(X),sum(fills),clip,flush=True)
    return np.array(X),np.array(I),np.array(Y),np.array(days),np.array(fills)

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
    raw,img,labels,_,_=data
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
        if dim==1:x=raw[idx]
        else:x=np.unpackbits(img[idx],axis=1).reshape(-1,160,300,7).astype('f')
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
    return evaluate(chosen,8000,10000),epoch,best

def report(data,models):
    _,_,Y,ds,filled=data
    Y=Y[8000:];ds=ds[8000:];filled=filled[8000:].astype(bool)
    assert len(Y)==2000
    stats=[]
    for i,p in enumerate(models):
        rank=np.argsort(-p[:,0,0].reshape(-1,20),axis=1,kind='stable')
        pick=np.zeros((100,20),bool)
        pick[np.arange(100)[:,None],rank[:,:2]]=True
        pick=pick.ravel()
        for a in range(2):
            for k in range(3):
                y=Y[:,a,k];ok=y>=0
                selected=pick&ok
                counts=[int(np.sum(selected&(y==z))) for z in range(3)]
                print('METRIC',i+1,a,k,ok.sum(),(y==0).sum(),(pick&~filled).sum(),*counts,round(ap(y[ok],p[ok,k,0]),6),flush=True)
                if a==k==0:
                    stats.append(np.stack([selected,selected&(y==0),selected&(y==1)],axis=1))
    blocks=(ds-ds.min())//20
    agg=np.array([np.stack(stats)[:,blocks==u].sum(1) for u in np.unique(blocks)])
    rng=np.random.default_rng(53)
    sums=agg[rng.integers(len(agg),size=(2000,len(agg)))].sum(1)
    frac=sums[:,:,1:]/np.maximum(sums[:,:,:1],1)
    for i,j in [(3,1),(3,2),(1,0),(2,0)]:
        print('DELTA',i+1,j+1,np.round(np.percentile(100*(frac[:,i]-frac[:,j]),[2.5,97.5],axis=0),3).tolist())

if __name__=='__main__':
    start=monotonic()
    data=prepare()
    models=[]
    for dim in [1,2]:
        for ma in [False,True]:
            preds=[]
            for seed in [13,37,53]:
                p,ep,metric=fit(data,dim,ma,seed)
                preds.append(p)
                print('FIT',dim,int(ma),seed,ep,round(metric,5),round(monotonic()-start),flush=True)
            models.append(np.mean(preds,axis=0))
    report(data,models)
    print('DONE',round(monotonic()-start))
