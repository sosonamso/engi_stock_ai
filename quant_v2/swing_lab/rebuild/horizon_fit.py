"""Cross-sectional return, time and shortfall objectives, fit only on prior years."""
import numpy as np

from ..data import O,C,SEG,HOLD
from ..evaluate import emit
from .paths import close_inputs

OBJECTIVES=('quick','week','month','quality','downside','payoff','original')
PARTS=('classic','path','graph','union')


def outcomes(db,t):
    """Use fixed-horizon marked values only for fitting. Execution is replayed independently."""
    sl=db.sl(t)
    assert t+HOLD < db.days
    sid=db.sid[sl]
    bars=db.tape[db.lut[t:t+HOLD+1,sid]]
    valid=(bars[:,:,SEG]==bars[0,:,SEG]).cumprod(axis=0).astype(bool)
    opened=bars[1,:,O]
    use=valid[1] & (opened>0) & (opened<=1.28*bars[0,:,C])
    okay=use & np.isfinite(db.net[sl]) & np.isfinite(db.utility[sl])
    if okay.sum()<80:
        return None,None
    def change(h):
        return np.where(valid[h,okay],bars[h,okay,C]/opened[okay]-1,-.30)
    short,week,month=[change(h) for h in (3,7,20)]
    low=np.where(valid[1:,okay],bars[1:,okay,C]/opened[None,okay]-1,-.30).min(0)
    net=db.net[sl][okay]
    atr=db.x[sl,32][okay]
    sigma=np.clip(atr,.018,.07)
    composite=(short/np.sqrt(3)+week/np.sqrt(7)+month/np.sqrt(20))/3
    x=np.column_stack([short/np.sqrt(3),week/np.sqrt(7),month/np.sqrt(20),
        np.clip(composite/sigma,-2,2)*.03,
        np.clip((month-.6*np.maximum(-low-.05,0))/np.sqrt(20),-.08,.08),
        net/np.sqrt(20),db.utility[sl][okay]/np.sqrt(20)])
    # Equal date weights, cap the influence of tail prints.
    x=np.clip(x,-.08,.08)
    return okay,x-x.mean(0)


def basis(z,state):
    a,b=state
    return np.column_stack((z,z*z,z*(2*a-1),z*(2*b-1)))


def fit(gram,rhs,dim,core,npath,parts,ridge=.10):
    """Leave out entire signal families via a refit, not by blanking fitted coefficients."""
    col=np.arange(len(gram))%dim
    matrices=[]
    for name in parts:
        selected={'classic':col<core, 'path':(col>=core)&(col<core+npath),
                  'graph':col>=core+npath, 'noGraph':col<core+npath,
                  'noPath':(col<core)|(col>=core+npath), 'union':col>=0}[name]
        a=gram[np.ix_(selected,selected)]
        p=np.zeros_like(rhs)
        p[selected]=np.linalg.solve(a+np.eye(len(a))*ridge*np.trace(a)/len(a),rhs[selected])
        matrices.append(p)
    return np.column_stack(matrices)


def estimate(db,parts=PARTS,half=3.,ridge=.10,trace=False,cache=None,variants=None):
    """One forward pass. Update moments at label maturity, freeze each January."""
    output={p:np.full((db.n,len(OBJECTIVES)),np.nan,dtype='f4') for p in parts}
    variants=variants or {}
    assert set(variants).isdisjoint(parts)
    output.update({p:np.full(db.n,np.nan,dtype='f4') for p in variants})
    moments={}
    delayed={}
    last=0
    rows=0
    for t,yr in enumerate(db.year):
        if yr<2011 or db.ptr[t+1]-db.ptr[t]<2:
            continue
        if t-HOLD in delayed:
            old,z=delayed.pop(t-HOLD)
            ok,y=outcomes(db,old)
            if ok is not None:
                key=int(yr)
                a=basis(z[ok],db.breadth[old])
                a-=a.mean(0)
                if key not in moments:
                    moments[key]=[np.zeros((a.shape[1],a.shape[1])),np.zeros((a.shape[1],y.shape[1]))]
                moments[key][0]+=a.T@a/len(a)
                moments[key][1]+=a.T@y/len(a)
                rows+=len(a)
        if cache is None:
            new,names,npath=close_inputs(db,t)
        else:
            new,names,npath=cache(t)
        sl=db.sl(t)
        core=db.z.shape[1]
        z=np.column_stack([db.z[sl],new])
        delayed[t]=(t,z)
        if yr<db.first:continue
        if yr!=last:
            eligible=[y for y in sorted(moments) if y<yr]
            assert eligible and max(eligible)<yr
            def history(h):
                return [sum((2**(-(yr-1-y)/h) if h else 1.)*moments[y][i]
                            for y in eligible) for i in (0,1)]
            gram,rhs=history(half)
            coef=fit(gram,rhs,z.shape[1],core,npath,parts,ridge)
            assert np.isfinite(coef).all()
            extra={}
            for kind,(h,penalty) in variants.items():
                a,b=history(h) if h!=half else (gram,rhs)
                extra[kind]=fit(a,b,z.shape[1],core,npath,('union',),penalty)[:,OBJECTIVES.index('payoff')]
            if trace:
                w=coef[:,-len(OBJECTIVES):].reshape(4,z.shape[1],-1)
                ids=np.argsort(-np.abs(w[0,core:,:]),axis=0)[:5].T
                emit('rCoef',yr=yr,end=max(eligible),dim=len(z[0]),
                     leading={key:[[names[j],w[0,core+j,k]] for j in i]
                              for k,(key,i) in enumerate(zip(OBJECTIVES,ids))})
            last=yr
        design=basis(z,db.breadth[t])
        pred=design@coef
        for p,block in zip(parts,np.split(pred,len(parts),axis=1)):
            output[p][sl]=block
        for kind,w in extra.items():
            output[kind][sl]=design@w
    for matrix in output.values():
        assert np.isfinite(matrix[db.year[db.t]>=db.first]).all()
    print('REBUILD_SCORES',db.dates[-1],len(parts),len(OBJECTIVES),rows,flush=True)
    return output
