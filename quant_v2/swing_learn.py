"""Out-of-time probabilities of timeout, profit first or stop first. No credentials."""
import json
from pathlib import Path
import numpy as np

NAMES=('logit','xgb','lgb','cat')

def make(name):
    if name=='logit':
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=60,solver='newton-cholesky',tol=1e-9)
    if name=='xgb':
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method='hist',n_estimators=65,max_depth=5,learning_rate=.09,
                             max_bin=64,subsample=.85,colsample_bytree=.85,n_jobs=3,random_state=71)
    if name=='lgb':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=65,num_leaves=24,learning_rate=.09,max_bin=63,min_child_samples=200,
                              colsample_bytree=.85,n_jobs=3,random_state=71,verbosity=-1,force_col_wise=True)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=65,depth=5,learning_rate=.09,thread_count=3,random_seed=71,
                              border_count=64,verbose=False,allow_writing_files=False,loss_function='MultiClass')

def fit_logit(x,y,probe,repeat=False):
    """Check the penalized multinomial likelihood's gradient, including intercepts."""
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    design=np.ascontiguousarray(x,dtype=np.float64)
    def checked(a,b):
        mdl=make('logit')
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            mdl.fit(a,b)
        residual=mdl.predict_proba(a)
        residual[np.arange(len(b)),b]-=1.
        grad=(residual.T@a+mdl.coef_)/len(b)
        err=max(np.max(np.abs(grad)),np.max(np.abs(residual.mean(0))))
        if not np.isfinite(err) or err>1e-7:raise ValueError('logit gradient')
        return mdl,err
    model,err=checked(design,y)
    if repeat:
        other,err2=checked(np.ascontiguousarray(design[::-1]),y[::-1].copy())
        diff=np.max(np.abs(model.predict_proba(probe)-other.predict_proba(probe)))
        if not np.isfinite(diff) or diff>1.e-6:raise ValueError('logit stability')
        print('LOGIT_CHECK',int(model.n_iter_.max()),float(max(err,err2)),float(diff),flush=True)
    return model

def save_checked(model,x,name,label):
    out=Path('final')
    out.mkdir(exist_ok=True)
    raw=out/(name+'_'+label)
    if name=='logit':
        param=dict(b=model.intercept_.tolist(),w=model.coef_.tolist())
        raw.with_suffix('.json').write_text(json.dumps(param))
        p=json.loads(raw.with_suffix('.json').read_text())
        pred=np.exp(x@np.array(p['w']).T+p['b'])
        pred/=pred.sum(1)[:,None]
    elif name=='lgb':
        import lightgbm
        path=str(raw)+'.txt'
        model.booster_.save_model(path)
        pred=lightgbm.Booster(model_file=path).predict(x,num_threads=3)
    else:
        path=str(raw)+('.ubj' if name=='xgb' else '.cbm')
        model.save_model(path)
        other=make(name)
        other.load_model(path)
        pred=other.predict_proba(x)
    np.testing.assert_allclose(model.predict_proba(x),pred,rtol=2e-5,atol=1e-6)


def fit(name,label,x,rows,years,ends,ptr,repeat=False):
    k=6 if label=='C' else 5
    y=rows[:,k].astype(int)
    out=np.full((len(x),3),np.nan,dtype=np.float32)
    for year in range(2019,2028):
        train_end=ptr[np.searchsorted(ends,str(year)+'0101')]
        # Systematic one-fifth sampling with a fixed random offset in each group.
        starts=np.arange(0,train_end-4,5)
        take=starts+np.random.default_rng(771).integers(5,size=len(starts))
        take=take[y[take]>=0]
        if name=='logit':
            probe=x[-528:] if year==2027 else x[years==year]
            mdl=fit_logit(x[take],y[take],probe,repeat=repeat)
            del probe
        else:
            mdl=make(name)
            mdl.fit(x[take],y[take])
        if year==2027:
            save_checked(mdl,x[-528:],name,label)
            print('FITTED',name,label,len(take),flush=True)
            break
        pred=years==year
        if train_end>np.flatnonzero(pred)[0]:
            raise ValueError('label overlap')
        out[pred]=mdl.predict_proba(x[pred])
    if not np.isfinite(out[years>=2019]).all():
        raise ValueError('prediction')
    return out

def train(names,labels,repeat=False):
    from sklearn.metrics import roc_auc_score
    import warnings
    warnings.filterwarnings("ignore",message="X does not have valid feature names")
    _,ptr,meta=json.loads(Path('days.json').read_text())
    x=np.column_stack((np.load('z.npy',mmap_mode='r'),
                      np.repeat(np.load('market.npy').astype('float32'),np.diff(ptr),axis=0)))
    rows=np.load('rows.npy',mmap_mode='r')
    years=np.repeat(np.array([int(v[0][:4]) for v in meta]),np.diff(ptr))
    for name in names:
        for label in labels:
            endcol=2 if label=='C' else 1
            ends=np.array([a[endcol] for a in meta])
            if not np.all(ends[1:]>=ends[:-1]):
                raise ValueError('calendar')
            probs=fit(name,label,x,rows,years,ends,ptr,repeat=repeat)
            np.save(name+label+'.npy',probs)
            for start,stop in [(2019,2022),(2023,2025),(2026,2026)]:
                y=rows[:,6 if label=='C' else 5]
                mask=(years>=start)&(years<=stop)&(y>=0)&np.repeat(ends<str(stop+1)+'0101',np.diff(ptr))
                target=(y[mask]==1).astype(int)
                pp=probs[mask,1]
                vals=[len(pp),float(target.mean()),float(pp.mean()),float(roc_auc_score(target,pp)),
                      float(np.mean((target-pp)**2)),float(target[pp>=np.quantile(pp,.9)].mean())]
                print('CLASSIFY',name,label,start,json.dumps(vals),flush=True)
