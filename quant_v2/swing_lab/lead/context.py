"""Leadership, supply and the tape before the run. No raw price or ID inputs."""
import numpy as np
from ..data import C,H,L,VOL,O
from ..pullback.events import charts, features


def before(c,h,l,v):
    """Pressure measures in a context of 41 closes. Last 40 returns."""
    ret = c[:,1:]/c[:,:-1]-1
    mean = v[:,1:].mean(1)
    heavy = v[:,1:] > 1.2*mean[:,None]
    close = c[:,1:]
    w = (h-l)[:,1:]
    loc = np.where(w>0,(2*close-h[:,1:]-l[:,1:])/np.maximum(w,1.e-9),0.)
    u = v[:,1:]
    return np.column_stack([
        (u*np.sign(ret)).sum(1)/u.sum(1), (loc*u).sum(1)/u.sum(1),
        ((ret>.01)&heavy).mean(1), ((ret<-.01)&heavy).mean(1),
        np.log(v[:,-10:].mean(1)/v[:,-40:-10].mean(1)),
        close[:,-1]/close[:,-21]-1, close[:,-1]/h.max(1)-1,
        1-l.min(1)/h.max(1), (close/np.maximum.accumulate(close,axis=1)-1).min(1),
        np.std(ret,axis=1), np.max(ret,axis=1), np.min(ret,axis=1),
        (w/close).mean(1), ((w/close)[:,-5:]).mean(1)
    ])


def extra_block(db, tr, ix):
    t = db.t[ix]
    assert (t >= 120).all()
    bars = db.lut[t[:,None]+np.arange(-120,1),db.sid[ix,None]]
    c, high, low, vol = (db.tape[bars,j] for j in (C,H,L,VOL))
    close = c[:,-1]
    # The earlier 40 returns end 20 sessions ago. Thus no event-day volume
    # enters the estimates of pre-run accumulation/distribution.
    history = before(*(v[:,-61:-20] for v in (c,high,low,vol)))
    older = before(*(v[:,-101:-60] for v in (c,high,low,vol)))
    ok = tr.valid[ix]
    def above(x):
        return np.where(ok,close/np.maximum(x[ix],1.e-10)-1,0.)
    def rel(x,y):
        return np.where(ok,x[ix]/np.maximum(y[ix],1.e-10)-1,0.)
    a = np.maximum(high[:,1:],c[:,:-1])-np.minimum(low[:,1:],c[:,:-1])
    trange = a/c[:,:-1]
    dry = np.log(vol[:,-3:].mean(1)/vol[:,-53:-3].mean(1))
    quiet = trange[:,-3:].mean(1)/np.maximum(trange[:,-53:-3].mean(1),1.e-6)
    supply = np.array([1-low[:,j:k].min(1)/high[:,j:k].max(1) for j,k in
                       [(-65,-25),(-25,-10),(-10,-4),(-4,None)]])
    age = high[:,-65:][:,::-1].argmax(1)
    weakness = (c[:,-20:] < c[:,-21:-1]) & (vol[:,-20:] > vol[:,-21:-1])
    x = np.column_stack([
        ok,tr.trend[ix],tr.score[ix],above(tr.ma50),above(tr.ma150),above(tr.ma200),
        rel(tr.ma50,tr.ma150),rel(tr.ma150,tr.ma200),tr.slope[ix],
        above(tr.pivot),above(tr.trough),dry,quiet,*supply,age,weakness.mean(1),
        ((high[:,-15:]>=close[:,None]) & (low[:,-15:]<=close[:,None])).mean(1),
        (high[:,-60:] > close[:,None]).mean(1), close/c[:,-6:].min(1)-1.,
        np.log(vol[:,-5:].mean(1)/vol[:,-60:].mean(1)), history, older
    ])
    if not np.isfinite(x).all():
        raise ValueError('non-finite context')
    return x.astype('f4')


def context(db,tr,ix):
    return np.vstack([extra_block(db,tr,ix[i:i+2048]) for i in range(0,len(ix),2048)])


def aligned(db,tr,setup):
    """A matched-width ablation isolates information from architecture size."""
    x,seq = features(db,setup.e)
    added = context(db,tr,setup.e.ix)
    m = np.column_stack([x,added])
    empty = m.copy()
    empty[:,x.shape[1]:] = 0.
    return dict(old=x,padded=empty,context=m),seq


def special(db,tr,setup):
    """For a new event family use a general layout valid for pivots of any age."""
    e = setup.e
    a = db.tape[db.lut[e.t,e.sid]]
    ix = e.ix
    extra = context(db,tr,ix)
    path = np.vstack([charts(db,ix[i:i+2048]) for i in range(0,len(ix),2048)])
    x = np.column_stack([db.z[ix], db.x[ix][:,[0,1,2,3,4,20,21,24,25,26,32,33,37,39,40,41,44]],
                         extra,db.breadth[e.t],db.breadth[e.t-5],db.breadth[e.t-20],
                         setup.rank,e.t-e.day,e.t-e.origin,e.peak/e.base-1,
                         a[:,C]/setup.pivot-1,a[:,C]/e.peak-1,a[:,L]/setup.pivot-1,
                         (a[:,C]-a[:,O])/np.maximum(a[:,H]-a[:,L],1.e-9),
                         setup.masks['quiet']]).astype('f4')
    if not np.isfinite(x).all():
        raise ValueError('non-finite specialist inputs')
    return x,path
