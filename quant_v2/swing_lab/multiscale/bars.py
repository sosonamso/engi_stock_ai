"""Calendar bars from observed Korean sessions, through each decision close."""
from dataclasses import dataclass
from datetime import date
import numpy as np
from ..data import SEG,O,C,H,L,VOL

@dataclass(frozen=True)
class Calendar:
    weekday: np.ndarray
    first: np.ndarray
    number: np.ndarray
    serial: np.ndarray

def calendar(dates):
    days=[date.fromisoformat(s) for s in dates]
    w=np.array([d.weekday() for d in days])
    ordinal=np.array([d.toordinal() for d in days])
    if (np.diff(ordinal)<=0).any() or (w>4).any():
        raise ValueError('ordered weekday sessions required')
    serial=ordinal-w
    # The first index of an observed week can be identified at the session
    # itself. No request for the last observation of the current week.
    first,number=np.unique(serial,return_index=True,return_inverse=True)[1:]
    return Calendar(w,first,number,serial)

def bounds(cal,t,size,how):
    """Each interval is inclusive. Omit calendar weeks with no trading."""
    t=np.asarray(t,dtype=int)
    if (t<0).any() or size<1:raise ValueError('time')
    offset=np.arange(1-size,1)
    if how in ('week','partial','friday'):
        today=cal.number[t]
        if how=='friday' and (cal.weekday[t]!=4).any():raise ValueError('not Friday')
        lag=int(how=='week')
        ix=today[:,None]-lag+offset
        if (ix<0).any():raise ValueError('short weekly history')
        start=cal.first[ix]
        end=np.empty_like(start)
        end[:,:-1]=start[:,1:]-1
        end[:,-1]=cal.first[today]-1 if lag else t
    elif how in ('daily','stale','five'):
        scale=5 if how=='five' else 1
        last=t if how!='stale' else cal.first[cal.number[t]]-1
        end=last[:,None]+offset*scale
        start=end+1-scale
    else:
        raise ValueError('resolution')
    if (start[:,0]<1).any() or (end[:,-1]>t).any():raise ValueError('bounds')
    assert np.all((end>=start)&(end-start<5))
    return start,end

def locate(db,sid,t,starts,ends):
    """Expand spans into observed slots. Missing weekday slots never read ahead."""
    n,m=starts.shape
    count=ends-starts+1
    width=int(count.max())
    offsets=np.arange(width)
    valid=offsets<count[:,:,None]
    days=np.minimum(starts[:,:,None]+offsets,ends[:,:,None])
    index=db.lut[days,sid[:,None,None]]
    seg=db.tape[db.lut[t,sid],SEG]
    before=db.lut[starts[:,0]-1,sid]
    if not ((seg>0).all() and (db.tape[index,SEG]==seg[:,None,None]).all()
            and (db.tape[before,SEG]==seg).all()):
        raise ValueError('chart discontinuity')
    return index,valid,before

def reduce(db,ix,valid):
    """Rows of O,C,H,L, volume per trading session and session count."""
    blocks=db.tape[ix]
    count=valid.sum(2)
    values=np.stack([blocks[:,:,0,O],blocks[:,:,-1,C],blocks[:,:,:,H].max(2),
                    blocks[:,:,:,L].min(2),(blocks[:,:,:,VOL]*valid).sum(2)/count,
                    count],axis=2)
    assert np.isfinite(values).all() and values.min()>0
    return values

def bars(db,cal,ids,size=40,how='week',chunk=2048):
    ids=np.asarray(ids,dtype=int)
    if how=='inside':
        # The same 40 complete weeks as 'week', with every individual
        # OHLCV observation preserved in chronological order, right aligned.
        size0=size*5
    else:size0=size
    allx=np.empty((len(ids),size0,6))
    prev=np.empty(len(ids))
    for head in range(0,len(ids),chunk):
        sl=slice(head,head+chunk)
        t,sid=db.t[ids[sl]],db.sid[ids[sl]]
        a,b=bounds(cal,t,size,'week' if how=='inside' else how)
        ix,valid,before=locate(db,sid,t,a,b)
        prev[sl]=db.tape[before,C]
        if how!='inside':
            allx[sl]=reduce(db,ix,valid)
        else:
            j,_,_=np.nonzero(valid)
            lines=valid.sum((1,2))
            col=np.arange(len(j))-(np.cumsum(lines)[j]-size0)
            tmp=allx[sl]
            p=prev[sl,None,None]
            tmp[:,:,:4]=p
            tmp[:,:,4:]=0.
            tmp[j,col,:5]=db.tape[ix[valid]][:,[O,C,H,L,VOL]]
            tmp[j,col,5]=1
    return allx,prev

def paths(x,prev):
    """Stock-only tensor, no rank, peer, day name, price level or label.
    Transformations use fixed scales and this example's own prefix.
    """
    o,c,h,l,v,n=x.transpose(2,0,1)
    if not (np.isfinite(x).all() and (l>0).all() and (prev>0).all()):
        raise ValueError('nonpositive price')
    div=np.sqrt(np.maximum(n,1))
    former=np.column_stack([prev,c[:,:-1]])
    valid=n>0
    vbar=(v*valid).sum(1)/valid.sum(1)
    width=np.maximum(h-l,h*1.e-7)
    x=np.stack([np.log(o/former)/(.025*div),np.log(c/former)/(.04*div),
                np.log(h/former)/(.04*div),np.log(l/former)/(.04*div),
                (c-o)/width, (2*c-l-h)/width, np.log(np.maximum(v,1.e-20)/vbar[:,None]),
                np.log(c/c[:,-1:])/.30],axis=2)
    x[~valid]=0.
    assert np.isfinite(x).all()
    return np.clip(x,-5,5).astype('f4')

def sequence(db,cal,ids,how,size=40):
    return paths(*bars(db,cal,ids,size,how))
