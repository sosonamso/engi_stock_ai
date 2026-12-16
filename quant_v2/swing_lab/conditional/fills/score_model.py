"""Compare forecasts without using the current year to calibrate them."""
from types import SimpleNamespace
import numpy as np
from ...evaluate import emit
from ...rebuild.validation import circular_sum
from .hold_points import QUANTILES
from .score_targets import masks

MODELS=('market','regime','rank','cell','day','block','blend','display')
HORIZONS=(1,5,20)
WIDTH=20
PRIOR=12.
REPS=4000


def rows(y,g,n):
    count=np.bincount(g,minlength=n)
    returns=np.bincount(g,weights=y,minlength=n)
    wins=np.bincount(g,weights=y>0,minlength=n)
    loss=np.bincount(g,weights=y<=-8,minlength=n)
    values=np.column_stack((returns,wins,loss))/np.maximum(count[:,None],1)
    return count,values


def groups(y,cell,n,t,width):
    """Each non-empty block gets one vote. Internal orders share that vote."""
    r=(t-t.min())//width
    size=n*(1+r.max())
    count,result=rows(y,n*r+cell,size)
    valid=(count.reshape(-1,n)>0).sum(0)
    return valid,result.reshape(-1,n,result.shape[1]).sum(0)/np.maximum(1,valid[:,None])


def fit(y,t,state,bucket):
    if not np.isfinite(y).all() or np.any(t[1:]<t[:-1]):raise ValueError('training')
    c=11*state+bucket
    market=rows(y,np.zeros(len(y),int),1)[1]
    ng,rg=rows(y,state,6)
    nr,rank=rows(y,bucket,11)
    nc,cell=rows(y,c,66)
    nd,day=groups(y,c,66,t,1)
    nb,block=groups(y,c,66,t,WIDTH)
    na,prior=groups(y,bucket,11,t,WIDTH)
    base=np.tile(market,(66,1))
    m=dict(market=base,rank=np.tile(np.where(nr[:,None],rank,market),(6,1)),
           regime=np.repeat(np.where(ng[:,None],rg,market),11,axis=0))
    p=np.tile(np.where(na[:,None],prior,market),(6,1))
    mix=(nb[:,None]*block+PRIOR*p)/(nb[:,None]+PRIOR)
    m.update(cell=np.where(nc[:,None],cell,p),day=np.where(nd[:,None],day,p),
            block=np.where(nb[:,None],block,p),blend=mix)
    return SimpleNamespace(models=m,n=nc,days=nd,blocks=nb)


def mature(z,yr,h):
    return (z.t+h<np.searchsorted(z.db.dates,str(yr)+'0101'))&np.isfinite(z.returns[h])


def records(z,training,edge,h,legacy=False):
    mask=training&np.isfinite(z.legacy) if legacy else training
    y=z.legacy[mask] if legacy else z.returns[h][mask]
    return fit(y,z.t[mask],z.states[mask],np.searchsorted(edge,z.raw[mask]))


def prepare(z):
    ids=np.flatnonzero(z.year>=2022)
    output={h:{k:np.full((len(ids),3),np.nan,dtype='f8') for k in MODELS if h==20 or k!='display'} for h in HORIZONS}
    ref={}
    for yr in range(2022,2027):
        cutoff=np.searchsorted(z.db.dates,str(yr)+'0101')
        valid=mature(z,yr,20)
        ip=np.flatnonzero(z.year[ids]==yr)
        test=ids[ip]
        assert yr==z.year[test].min() and z.t[valid].max()+20<cutoff<=z.t[test].min()
        edge=np.quantile(z.raw[valid],QUANTILES)
        bucket=np.searchsorted(edge,z.raw[test])
        assert np.array_equal(bucket,z.bucket[test])
        state=z.states[test]
        cell=state*11+bucket
        official=records(z,valid,edge,20,True)
        pt=official.models['cell'][:,0]
        exists=(official.n>=100)&(official.days>=40)
        display=np.where(exists,np.clip(np.rint(50+10*pt),0,100),-1)
        assert np.array_equal(display[cell],z.points[test])
        ref[yr]=(official,edge,display)
        for h in HORIZONS:
            use=mature(z,yr,h)
            assert z.t[use].max()+h<cutoff<=z.t[test].min()
            approach=records(z,use,edge,h)
            for name,val in approach.models.items():output[h][name][ip]=val[cell]
            if h==20:
                output[h]['display'][ip]=np.where(exists[cell,None],official.models['cell'][cell],np.nan)
            emit('rsForecastFit',year=yr,horizon=h,train=use.sum(),dates=len(np.unique(z.t[use])),
                last=z.db.dates[z.t[use].max()+h],first=z.db.dates[z.t[test].min()],
                n=len(test),published=exists[cell].sum(),same=(display[cell]==z.points[test]).sum())
    for values in output.values():
        for name,pred in values.items():
            if name!='display':assert np.isfinite(pred).all()
    return SimpleNamespace(ids=ids,models=output,ref=ref)


def probabilities(q,y):
    """In percentage units for means. Win and tail are separate Bernoulli events."""
    pred=q[:,0]
    truth=y>0
    low=y<=-8
    err=pred-y
    return dict(expect=pred.mean(),observed=y.mean(),bias=err.mean(),rmse=np.mean(err*err)**.5,
       mae=np.abs(err).mean(),predWin=100*q[:,1].mean(),win=100*truth.mean(),
       predLoss=100*q[:,2].mean(),risk=100*low.mean(),
       brier=np.mean((q[:,1]-truth)**2),brierLoss=np.mean((q[:,2]-low)**2))


def paired(q,base,y,t,span):
    """Per-order squared-error difference. Positive improvement favors q."""
    a,b=span
    good=y>0
    d=np.zeros((b-a+1,5))
    values=np.column_stack([np.ones(len(t)),(base[:,0]-y)**2-(q[:,0]-y)**2,
       (base[:,1]-good)**2-(q[:,1]-good)**2,
       (base[:,2]-(y<=-8))**2-(q[:,2]-(y<=-8))**2,
       np.abs(base[:,0]-y)-np.abs(q[:,0]-y)])
    np.add.at(d,t-a,values)
    result={}
    if (d[:,0]>0).sum()<5 or len(d)<60:return result
    sim=circular_sum(d,60,REPS,107130+len(d))
    valid=sim[:,0]>0
    result['defined']=100.*valid.mean()
    dist=sim[valid,1:]/sim[valid,0,None]
    for j,k in enumerate(('mse','win','tail','abs')):
        result[k]=values[:,j+1].mean()
        if valid.mean()>=.95:result[k+'CI']=np.percentile(dist[:,j],[2.5,97.5])
    return result


def evaluate(z,w):
    ix=w.ids
    t=z.t[ix]
    sets=masks(z)
    db=z.db
    spans={'main':db.span(2022,2026),'before':db.span(2022,2023),'middle':db.span(2024,2025)}
    spans.update({str(q):db.span(q,q) for q in range(2022,2027)})
    for h,bank in w.models.items():
        y=z.returns[h][ix]
        for p,span in spans.items():
            first,last=span
            valid=(t>=first)&(t+h<=last)
            names=('all','base','high','exact','sparse','unscoredTop') if p in ('main','2026') else ('all','base','high')
            for name in names:
                keep=np.flatnonzero(valid&sets[name][ix])
                n=len(keep)
                if n<10:continue
                days=len(np.unique(t[keep]))
                sample=y[keep]
                for model,a in bank.items():
                    if model=='display' and name in ('sparse','unscoredTop'):continue
                    q=a[keep]
                    assert np.isfinite(q).all()
                    same=dict(period=p,horizon=h,group=name,mode=model,n=n,dates=days)
                    emit('rsForecastCheck',**same,**probabilities(q,sample))
                    if p in ('main','2026') and model in ('blend','block','market','rank','display'):
                        b=bank['cell'][keep]
                        result=paired(q,b,sample,t[keep],span)
                        if result:emit('rsForecastPair',control='cell',**same,**result)
