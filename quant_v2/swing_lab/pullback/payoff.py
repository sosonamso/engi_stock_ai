"""Does forecasting the cash payoff directly improve on classifying a rally?"""
from dataclasses import replace
import numpy as np

from ..evaluate import emit
from ..network import expected
from .model import create,scale,moments,DEEP
from .walk import PRIMARY,labels,folds,annual,SEEDS
from .events import find,features
from .metrics import describe,blocks
from .report import masks
from .outcomes import play
from .book import instructions,simulate,record

SHORT = replace(PRIMARY,stop=.03)
SHORT6 = replace(SHORT,gain=.06)


def shrink(prior,realized,x):
    """Forecast-to-realized regression using only previous out-of-fold predictions.
    Shrink the slope toward zero by adding 50% to the empirical variance.
    """
    if len(prior)!=len(realized) or len(prior)<50:
        raise ValueError('prior sample')
    score = prior-prior.mean()
    b = np.clip(score@(realized-realized.mean())/max(1.e-10,1.5*(score@score)),0.,1.)
    return realized.mean()+b*(x-prior.mean())


def utility(db,e,o,x,seq,rule,years=range(2016,2027),epochs=6,seeds=SEEDS):
    """Six independent multi-task nets. P(gain), gain and loss sizes conditional
    on the sign, and P(net <= -8%). No truncation of training or realized losses.
    """
    keys = ['net','risk','gain','linear']
    raw = {k:np.full(len(e),np.nan) for k in keys}
    picks = {k:np.zeros(len(e),bool) for k in keys+['calibrated','positive']}
    observed = np.full(len(e),np.nan)
    for y in years:
        start,end = db.span(y,y)
        tr,te,past = folds(e,o.fill,start,end,rule.maturity)
        norm = moments(x[tr])
        a,b = scale(x[tr],norm),scale(x[te],norm)
        target = o.net[tr].astype('f4')
        train = seq[tr]
        test = seq[te]
        preds = []
        for seed in seeds:
            for j,kind in enumerate(DEEP):
                net = create(kind,x.shape[1],seed+10000*y+j,seq.shape[1:])
                net.fit(a,target,train,epochs=epochs,batch=512)
                preds.append(net.predict(b,test))
        forecast = np.mean(preds,axis=0)
        # Aggregate per model before averaging EV to preserve conditional terms.
        raw['net'][te],raw['risk'][te] = np.mean([np.asarray(expected(p)) for p in preds],axis=0)
        raw['gain'][te] = forecast[:,0]
        design = a.astype('f8')
        ridge = np.linalg.solve(design.T@design+len(a)*.25*np.eye(a.shape[1]),
                                design.T@(target-target.mean()))
        raw['linear'][te] = target.mean()+b@ridge
        history = past&np.isfinite(raw['net'])
        if history.sum()>=50:
            known = history&o.fill
            for name,v in raw.items():
                picks[name][te] = v[te] >= np.quantile(v[history],.90)
            calibrated = shrink(raw['net'][known],o.net[known],raw['net'][te])
            observed[te] = calibrated
            picks['positive'][te] = calibrated>0
            picks['calibrated'][te] = calibrated>=.005
    return raw,picks,observed


def summary(db,e,o,tag,picks,score,rule):
    empty = [[] for _ in range(db.days)]
    extreme = replace(rule,slip=.002,through=.002,extra_stop=.002,cut=1.)
    stress = play(db,e,extreme)
    for name,pick in picks.items():
        rank = score.get(name,score['net'])
        queue = instructions(db,e,pick,rank)
        for period,years in [('dev',(2019,2023)),('test',(2024,2026)),('whole',(2019,2026))]:
            a,b = db.span(*years)
            use = pick & (e.t>=a)&(e.t<=b)
            for case,out,recipe in [('std',o,rule),('hard',stress,extreme)]:
                if case=='hard' and period!='test':
                    continue
                emit('pbPay',group=tag,mode=name,case=case,period=period,**describe(out,use),
                     **blocks(e,out,use,(a,b),20))
                r,info = simulate(db,(a,b),empty,e,queue,'dip',recipe,out)
                emit('pbPayBook',group=tag,mode=name,case=case,period=period,**record(r),**info)


def study(db):
    e = find(db)
    x,seq = features(db,e)
    for tag,rule in [('normal',PRIMARY),('short',SHORT),('short6',SHORT6)]:
        o,y = labels(db,e,rule)
        score,picks = dict(),dict()
        if tag!='short6':
            score,picks,p = utility(db,e,o,x,seq,rule)
            for k in ('calibrated','positive'):
                score[k] = p
            for year in range(2019,2027):
                ok = o.fill&(db.year[e.t]==year)
                for name in ('all','net','calibrated'):
                    mask = ok if name=='all' else ok&picks[name]
                    emit('pbPayYear',group=tag,mode=name,year=year,n=mask.sum(),
                         raw=100*score['net'][mask].mean() if mask.any() else None,
                         expected=100*p[mask].mean() if mask.any() else None,
                         actual=100*o.net[mask].mean() if mask.any() else None)
        if tag!='normal':
            r = annual(db,e,x,seq,y,o,rule,tag=tag,controls=False)
            choices = masks(db,r)
            for method in ('q90','p55'):
                picks[method] = choices[method]
                score[method] = r.raw['joint'][:,0]
            score['net'] = score.get('net',score['q90'])
        summary(db,e,o,tag,picks,score,rule)
