"""Two independent CNN encoders, with an end-to-end interaction head."""
import numpy as np
from ..network import Network
from ..pullback.model import loss,logit
from ..pullback.walk import labels
from ..evaluate import emit
from .pixels import Conv2,pictures
from .bars import calendar,sequence
from .resolution import population,descendants
from .walk import train,forecasts,FIXED,SPANS
from .measure import choices,assessment,compare,offer_comparison


class Twin(Network):
    def __init__(self,dims,shape,seed,dtype=np.float32):
        if shape[0]!=2 or len(shape) not in (3,4):raise ValueError('two aligned examples')
        self.seq_shape=shape
        self.width=dims
        self.rng=np.random.default_rng(seed)
        self.params=[]
        self.towers=[]
        for j in range(2):
            sub=seed+5207+j*31415
            if len(shape)==4:
                model=Conv2(0,shape[1:],sub,dtype)
            else:
                model=Network(0,(32,),sub,shape[1:],dtype)
            d=model.params[-2].shape[0]
            model.params[-2:]=[(self.rng.normal(size=(d,16))*.85/np.sqrt(d)).astype(dtype),np.zeros(16,dtype)]
            self.towers.append(model)
            self.params.extend(model.params)
        self.head=Network(dims+48,(32,),seed+89391,None,dtype)
        self.params.extend(self.head.params)
        self.m=[np.zeros_like(p) for p in self.params]
        self.v=[np.zeros_like(p) for p in self.params]
        self.step=0

    def forward(self,x,seq,training=False):
        if x.shape[1]!=self.width or seq.shape!=(len(x),*self.seq_shape):raise ValueError('input dimensions')
        pair=[]
        zs=[]
        for j,block in enumerate(self.towers):
            y,c=block.forward(x[:,:0],seq[:,j],training)
            pair.append(c)
            zs.append(np.tanh(y))
        a,b=zs
        z=np.column_stack([x,a,b,a*b])
        v,c=self.head.forward(z,None,training)
        return v,(a,b,pair,c)

    def backward(self,cache,dy):
        a,b,pair,c=cache
        grads=self.head.backward(c,dy)
        # Head has one hidden layer. Propagate all the way into each encoder.
        dx=((dy@self.head.params[2].T)*c[0][1])@self.head.params[0].T
        da,db,dc=np.split(dx[:,self.width:],3,axis=1)
        left=self.towers[0].backward(pair[0],(da+dc*b)*(1-a*a))
        right=self.towers[1].backward(pair[1],(db+dc*a)*(1-b*b))
        return left+right+grads


def learn(kind,x,seq,y,seed,epochs=6,batch=256):
    if kind!='twin':raise ValueError('kind')
    net=Twin(x.shape[1],seq.shape[1:],seed)
    net.params[-1][:]=logit(y.mean(0))
    for h in range(epochs):
        idx=net.rng.permutation(len(x))
        for j in range(0,len(idx),batch):
            i=idx[j:j+batch]
            value,info=net.forward(x[i],seq[i],True)
            _,grad=loss(value,y[i])
            net.update(net.backward(info,grad),.002 if h<epochs*.65 else .0006)
    return net


def study(db):
    e,x,seq,groups=population(db,'retest')
    out,y=labels(db,e,FIXED)
    cal=calendar(db.dates)
    raw={}
    for family,source in [('path',sequence),('image',pictures)]:
        d,w=[source(db,cal,e.ix,key) for key in ('daily','week')]
        for name,left,right in [('Day',d,d),('Week',w,w),('Both',d,w),('Context',d,w)]:
            k=family+name
            raw[k]=train(db,e,out.fill,y,np.stack((left,right),axis=1),k,
                         x=x if name=='Context' else None,kinds=('twin',),learner=learn)
        del d,w
    raw['mixed']=(raw['imageBoth']+raw['pathBoth'])/2
    raw['context']=(raw['imageContext']+raw['pathContext'])/2
    raw['reference']=train(db,e,out.fill,y,seq,'reference',x=x)
    f=forecasts(db,e,out.fill,y,raw)
    assessment(db,e,out,f,base='pathDay',groups=groups,yearly=False)
    descendants(db,e,out,y,raw,'twin')
    choices(db,e,out,f,groups,extra=False)
    for pr,years in SPANS.items():
        a,b=span=db.span(*years)
        ix=out.fill&(e.t>=a)&(e.t+10<=b)
        for base,opts in [('pathDay',('pathWeek','pathBoth','mixed')),
                          ('imageDay',('imageWeek','imageBoth','mixed')),
                          ('reference',('pathContext','imageContext','context'))]:
            table={k:f[k].p[ix] for k in [base,*opts]}
            for rec in compare(e.t[ix],out.hit[ix],table,span,base):
                emit('mxTwin',period=pr,control=base,**rec)
    offer_comparison(db,e,out,{k:v.pick for k,v in f.items()},'reference',group='all')
