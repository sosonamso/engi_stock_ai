"""Causal D-close inputs. Rows = O,H,L,C,V. n=20 is only for display."""
import numpy as np
def _line(channel,x0,y0,x1,y1):
    n=max(abs(y1-y0),x1-x0)
    u=np.arange(n+1)/n
    channel[np.rint(y0+(y1-y0)*u).astype(int),np.rint(x0+(x1-x0)*u).astype(int)]=1
def transform(a,n=60):
    z=np.asarray(a,dtype=float)
    if n not in (20,60) or z.shape!=(n+59,5): raise ValueError('need n + 59 OHLCV rows ending at D')
    o,h,l,c,v=z.T
    if not np.isfinite(z).all() or z.min()<=0 or np.any(h<np.maximum(o,c)) or np.any(l>np.minimum(o,c)):raise ValueError('invalid OHLCV')
    sma=lambda x,k: np.convolve(x,np.ones(k),mode='valid')[-n:]/k
    runs=np.stack([sma(c,k) for k in (5,20,60)]+[sma(v,20)],axis=1)
    lo=min(l[-n:].min(),c.min());hi=max(h[-n:].max(),c.max())
    if lo==hi:lo,hi=.99*lo,hi*1.01
    volref=np.median(v[-n:])
    feat=np.column_stack([z[-n:],runs])
    prices=[0,1,2,3,5,6,7]
    feat[:,prices]=(feat[:,prices]-lo)/(hi-lo)
    if feat[:,prices].min()<-1e-7 or feat[:,prices].max()>1+1e-7: raise ValueError('scale')
    rel=feat[:,[4,8]]/volref
    feat[:,[4,8]]=np.log1p(rel.clip(0,128))/np.log(129)
    pic=np.zeros((160,300,7),dtype=np.uint8)
    y=121-np.rint(118*feat).astype(int)
    y[:,[4,8]]=159-np.maximum(1,np.rint(34*feat[:,[4,8]]).astype(int))
    step=300//n;w=1 if n==60 else 4
    for i,(a,b,e,f,t,*_) in enumerate(y):
        mid=int((i+.5)*step)
        ch=0 if c[i-n]>=o[i-n] else 2
        pic[b:e+1,mid,ch]=1
        pic[min(a,f):max(a,f)+1,mid-w:mid+w+1,ch]=1
        pic[t:159,mid-w:mid+w+1,1]=1
        for d in range(4):
            yi=y[i,5+d]
            if i==0:pic[yi,mid,d+3]=1
            else:_line(pic[:,:,d+3],mid-step,y[i-1,5+d],mid,yi)
    return feat.astype('f'),pic,runs,dict(low=float(lo),high=float(hi),median_volume=float(volref),volume_clips=int((rel>128).sum()))
