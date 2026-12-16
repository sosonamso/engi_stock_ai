"""A deterministic two-channel raster, and a small trainable 2-D CNN.

Each x pixel is an actual candle. Intensity encodes wick (1), body (3),
and lower-panel relative volume (2). A signed second channel gives candle
direction. No text, axis, returns after the signal, annotations, or tickers.
"""
import numpy as np
from ..network import Network
from ..pullback.model import loss,logit
from .bars import bars


def raster(x,price_rows=32,volume_rows=8):
    if x.ndim!=3 or x.shape[2]!=6 or min(price_rows,volume_rows)<2:
        raise ValueError('OHLCV cube')
    o,c,h,l,v,n=x.transpose(2,0,1)
    if not (np.isfinite(x).all() and (l>0).all() and (n>0).all() and (v>0).all()):
        raise ValueError('missing price')
    if (l>np.minimum(o,c)*(1+1e-7)).any() or (h<np.maximum(o,c)*(1-1e-7)).any():
        raise ValueError('OHLC')
    # Prices use a local log scale, volumes the mean of this chart only.
    hi,lo=h.max(1)[:,None],l.min(1)[:,None]
    step=(price_rows-1)/np.maximum(np.log(hi/lo),1.e-8)
    def y(num):
        return np.clip(np.floor(step*np.log(hi/num)+.50000001),0,price_rows-1).astype('i2')
    top,bottom=y(h),y(l)
    open_y,close_y=y(o),y(c)
    z=np.arange(price_rows,dtype='i2')[None,:,None]
    def marks(a,b):
        return (a[:,None,:]<=z)&(z<=b[:,None,:])
    wick=marks(top,bottom)
    body=marks(np.minimum(open_y,close_y),np.maximum(open_y,close_y))
    value=(np.floor(np.log1p(v/v.mean(1,keepdims=True))/np.log(4.)*volume_rows+.50000001)
           .clip(1,volume_rows))
    volume=np.arange(volume_rows,0,-1)[None,:,None]<=value[:,None,:]
    intensity=np.concatenate([wick.astype('i1')+2*body.astype('i1'),2*volume.astype('i1')],axis=1)
    direction=np.sign(c-o).astype('i1')[:,None,:]
    return np.stack([intensity,intensity*direction],axis=-1)


def pictures(db,cal,ids,frame,width=40,chunk=768):
    result=np.empty((len(ids),40,width,2),dtype='i1')
    for k in range(0,len(ids),chunk):
        j=slice(k,k+chunk)
        result[j]=raster(bars(db,cal,ids[j],width,frame)[0])
    return result


def scramble(image,seed=80327):
    """A separate deterministic permutation per example. Preserve the marginal
    shape of every column including the price and volume pairing.
    """
    out=np.empty_like(image)
    rng=np.random.default_rng(seed)
    for i in range(0,len(out),512):
        k=slice(i,i+512)
        j=rng.random((len(out[k]),out.shape[2])).argsort(1)
        out[k]=np.take_along_axis(image[k],j[:,None,:,None],axis=2)
    return out


def patches(x,stride):
    n,h,w,c=x.shape
    if stride==4 and h%4==0 and w%4==0:
        return x.reshape(n,h//4,4,w//4,4,c).transpose(0,1,3,2,4,5).reshape(-1,16*c)
    p=np.lib.stride_tricks.sliding_window_view(x,(4,4),axis=(1,2))[:,::stride,::stride]
    return p.transpose(0,1,2,4,5,3).reshape(-1,16*c)


def scatter(dy,shape):
    n,h,w,c=shape
    assert h%2==0 and w%2==0
    blocks=dy.reshape(n,h//2,w//2,4,4,c)
    # 4x4 filters, stride two, padding one, identical to the second layer.
    out=np.zeros((n,h+2,w+2,c),dtype=dy.dtype)
    for a in (0,2):
        for b in (0,2):
            out[:,a:a+h,b:b+w,:]+=blocks[:,:,:,a:a+2,b:b+2,:].transpose(
                0,1,3,2,4,5).reshape(n,h,w,c)
    return out[:,1:-1,1:-1,:]


class Conv2(Network):
    """Two shared 4x4 convolutions, nonlinearities, dense hidden layer, four logits."""
    def __init__(self,dims,shape,seed,dtype=np.float32):
        h,w,c=shape
        if h%8 or w%8 or min(h,w)<8:raise ValueError('multiples of eight')
        self.seq_shape=shape
        self.rng=np.random.default_rng(seed)
        self.params=[]
        for a,b,s in [(16*c,8,1.4),(128,12,1.4),(dims+(h//8)*(w//8)*12,32,1.3),(32,4,.1)]:
            self.params.extend([(self.rng.normal(size=(a,b))*s/np.sqrt(a)).astype(dtype),np.zeros(b,dtype)])
        self.m=[np.zeros_like(v) for v in self.params]
        self.v=[np.zeros_like(v) for v in self.params]
        self.step=0

    def forward(self,x,seq,training=False):
        n,h,w,c=seq.shape
        if seq.shape!=(len(x),*self.seq_shape):raise ValueError('image shape')
        inputs=seq.astype(self.params[0].dtype,copy=False)
        def activation(a,j):
            b=a@self.params[j]+self.params[j+1]
            slope=np.where(b>0,1.,.1).astype(b.dtype)
            if training and j==4:slope*=(self.rng.random(b.shape)>=.12)/.88
            return b*slope,slope
        a=patches(inputs,4)
        z,s=activation(a,0)
        mid=z.reshape(n,h//4,w//4,8)
        b=patches(np.pad(mid,((0,0),(1,1),(1,1),(0,0))),2)
        y,t=activation(b,2)
        hidden=np.column_stack([x,y.reshape(n,-1)])
        m,r=activation(hidden,4)
        return m@self.params[6]+self.params[7],(a,s,b,t,hidden,r,m,mid.shape,x.shape[1])

    def backward(self,cache,dy):
        a,s,b,t,h,r,m,shape,dims=cache
        dx=(dy@self.params[6].T)*r
        db=(dx@self.params[4].T)[:,dims:].reshape(t.shape)*t
        da=scatter(db@self.params[2].T,shape).reshape(s.shape)*s
        return [a.T@da,da.sum(0),b.T@db,db.sum(0),h.T@dx,dx.sum(0),m.T@dy,dy.sum(0)]


def learn_image(kind,x,seq,y,seed,epochs=6,batch=256):
    if kind!='image' or not len(x) or y.shape!=(len(x),4):raise ValueError('inputs')
    net=Conv2(x.shape[1],seq.shape[1:],seed)
    net.params[-1][:]=logit(y.mean(0))
    for j in range(epochs):
        order=net.rng.permutation(len(x))
        for k in range(0,len(order),batch):
            take=order[k:k+batch]
            pred,cache=net.forward(x[take],seq[take],True)
            _,gradient=loss(pred,y[take])
            net.update(net.backward(cache,gradient),.002 if j<epochs*.65 else .0006)
    return net
