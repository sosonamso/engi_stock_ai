"""Is the model identifying target proximity, a favorable path or higher EV?"""
from dataclasses import replace
import numpy as np

from ..data import C
from ..evaluate import emit
from ..pullback.walk import annual, labels
from ..pullback.outcomes import play, PRIMARY
from ..pullback.payoff import utility
from ..pullback.inputs import decisions, paired
from ..pullback.report import modelstats
from ..pullback.model import sigmoid
from ..pullback.evidence import prior_quantile
from ..pullback.metrics import auc
from .signals import inverse, leadership, retests
from .context import special
from .statistics import observed, event_summary
from .industry import peers
from .learn import REPEAT
from .replica import calendar


def costlier(rule):
    return replace(rule,slip=.002,through=.002,extra_stop=.002,cut=1.)


def distance(db,e):
    now = db.tape[db.lut[e.t,e.sid],C]
    raw = np.maximum(0.,e.peak/now-1.)
    return raw,np.maximum(raw,.08)


def simple(db,e,out,rule,target,raw,goal):
    """A three-variable logistic control, with no bars after selection."""
    price = db.x[e.ix,32]
    distance = goal if rule.reclaim else np.full(len(e),.08)
    z = np.column_stack([np.log(price),np.log1p(raw),np.log1p(distance),
                         distance/price,price*raw])
    v = np.full(len(e),np.nan)
    for year in range(2019,2027):
        start,end = db.span(year,year)
        use = out.fill & (e.t+rule.maturity<start)
        te = (e.t>=start)&(e.t<=end)
        train = z[use]
        mid = train.mean(0)
        scale = np.maximum(train.std(0),1.e-5)
        def features(x):
            return np.column_stack([np.ones(len(x)),np.clip((x-mid)/scale,-5,5)])
        a = features(train)
        y = target[use]
        coef = np.zeros(a.shape[1])
        ridge = np.r_[1.e-6,np.full(a.shape[1]-1,.005*len(a))]
        for _ in range(16):
            p = sigmoid(a@coef)
            g = a.T@(p-y)+ridge*coef
            h = a.T@((p*(1-p))[:,None]*a)+np.diag(ridge)
            coef -= np.clip(np.linalg.solve(h,g),-1.,1.)
        v[te] = sigmoid(features(z[te])@coef)
    return v


def additions(db,pat):
    sector = np.memmap(db.root/'peers',dtype='f8',mode='r').reshape(-1,3)[:,0]
    e = pat.e
    output = np.zeros((len(e),2))
    for t,left,n in zip(*np.unique(e.t,return_index=True,return_counts=True)):
        sl = db.sl(t)
        r = slice(left,left+n)
        output[r] = peers(sector[sl],db.x[sl,2],db.x[sl,20]>0)[e.ix[r]-sl.start]
    known = np.isfinite(output[:,0])
    up = (output[:,0]>=.70)&(output[:,1]>=.50)
    ctx = np.column_stack([known,np.nan_to_num(output-.5),up,up&pat.masks['power'],
                           up&pat.masks['dry'],up&pat.masks['quiet']])
    return ctx.astype('f4'),up


def emit_policy(tag,mode,e,out,hard,flag,spans,target,estimate=None):
    for pr,span in spans.items():
        summary = event_summary(e,out,flag,span)
        alt = event_summary(e,hard,flag,span,ci=False)
        inside,observ = observed(e,out,span)
        cut = flag & inside & observ.fill
        mean = 100*estimate[cut].mean() if estimate is not None and cut.any() else None
        emit('ldWhyPolicy',group=tag,period=pr,mode=mode,case=target,
             stress=alt.get('ev'),expected=mean,**summary)


def rank(db,pat,tag,x,seq,out,y,rule,spans,sector):
    e=pat.e
    goal='peak' if rule.reclaim else 'fixed'
    hard=play(db,e,costlier(rule))
    cfg=REPEAT if tag.endswith('Fresh') else {}
    r=annual(db,e,x,seq,y,out,rule,tag=tag,years=range(2019,2027),**cfg)
    prob=r.prob['joint']
    for pr,span in spans.items():
        window,info=observed(e,out,span)
        for k in ('joint','linear'):
            for j in (0,1,2):
                emit('ldWhyScore',group=tag,period=pr,case=goal,mode=k,head=j,
                     **modelstats(r,window&info.mature,k,j))
    flags=decisions(db,e,r.raw['joint'],prob)
    flags['profit']=prior_quantile(e.t,r.raw['joint'][:,2],db.year[e.t],db)
    flags['nonWarning']=~flags['warn75']
    core=pat.masks['quiet']&sector
    flags['rule']=core
    flags['ruleSafe']=core&~flags['warn75']
    flags['ruleHigh']=core&flags['q90']
    for key,mask in flags.items():
        emit_policy(tag,key,e,out,hard,mask,spans,goal)
    return prob.copy()


def study(db):
    tr=leadership(db)
    pat=retests(db,tr,inverse(db))
    e=pat.e
    dates=calendar(db)
    spans={k:dates[k] for k in ('test','pre','pool')}
    x,seq=special(db,tr,pat)
    more,strong=additions(db,pat)
    combined=np.column_stack([x,more])
    raw,d=distance(db,e)
    for kind,rule in [('peak',PRIMARY),('fixed',replace(PRIMARY,reclaim=False))]:
        out,y=labels(db,e,rule)
        hard=play(db,e,costlier(rule))
        baseline=simple(db,e,out,rule,y[:,0],raw,d)
        mask=prior_quantile(e.t,baseline,db.year[e.t],db)
        emit_policy('geometry','q90',e,out,hard,mask,spans,kind)
        emit_policy('geometry','p55',e,out,hard,baseline>=.55,spans,kind)
        preds={}
        for name,a in [('price',x),('peer',combined),('peerFresh',combined)]:
            tag=kind+'_'+name
            preds[name]=rank(db,pat,tag,a,seq,out,y,rule,spans,strong)
        for pr,span in spans.items():
            inside,observ=observed(e,out,span)
            ii=inside&observ.fill
            truth=out.hit[ii]
            matrix=np.column_stack([preds['price'][ii,0],baseline[ii],
                                    preds['peer'][ii,0],preds['peerFresh'][ii,0]])
            v,delta,ci,count=paired(e.t[ii],span,matrix,truth)
            for j,name in enumerate(('price','geometry','peer','peerFresh')):
                emit('ldWhyDelta',period=pr,case=kind,mode=name,metrics=v[:,j],
                     delta=delta[:,j],ci20=ci[0][:,j],ci60=ci[1][:,j],days=count)
            # Continuous distance and the distance with a flat 8% minimum use
            # no fitted transform. Only rank metrics are meaningful.
            emit('ldDistance',period=pr,case=kind,n=ii.sum(),raw=auc(truth,-raw[ii]),
                 clipped=auc(truth,-d[ii]),atr=auc(truth,db.x[e.ix[ii],32]),
                 near=(raw[ii]<=.08).sum(),closeNet=auc(out.net[ii]>0,-raw[ii]))
        for a,label in [(x,'value'),(combined,'industryValue')]:
            _,picks,expected=utility(db,e,out,a,seq,rule,years=range(2019,2027))
            for name,take in picks.items():
                emit_policy(label,name,e,out,hard,take,spans,kind,expected)
