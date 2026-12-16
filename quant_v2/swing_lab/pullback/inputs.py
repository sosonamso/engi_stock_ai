"""Fixed-width information removal tests and attribution of downside risk.

Same first dips, architecture, optimizer and random numbers. Retrain from
scratch with unavailable channels set to zero before normalization. All
computed scores stay in memory. No change to the original selection model.
"""
import numpy as np

from ..evaluate import emit
from ..rebuild.validation import circular_sum
from .events import find, features
from .walk import annual, labels, PRIMARY
from .evidence import projection, prior_quantile
from .metrics import auc, describe, blocks
from .book import instructions, simulate, record
from .report import STRESS
from .outcomes import play


SOURCES = ('complete','candle','rank50','mixed','numbers')
SAMPLES = {'dev':(2019,2023),'test':(2024,2026),'whole':(2019,2026)}


def visible(x,seq,kind):
    if kind not in SOURCES or x.shape != (len(seq),103) or seq.shape[1:]!=(40,8):
        raise ValueError('input schema')
    if kind=='complete':
        return x,seq
    tab,chart = np.zeros_like(x),np.zeros_like(seq)
    if kind in ('candle','mixed'):
        chart[:,:,:7] = seq[:,:,:7]    # remove market breadth
    if kind in ('rank50','mixed'):
        tab[:,:50] = x[:,:50]
    if kind=='numbers':
        tab[:] = x
    return tab,chart


def same_day(t,y,p,span):
    """Give each date with both classes one vote, using midranks for ties."""
    a,b = span
    if not (len(t)==len(y)==len(p)) or (np.diff(t)<0).any():
        raise ValueError('require sorted and aligned observations')
    out = np.full(b-a+1,np.nan)
    for d,left,n in zip(*np.unique(t,return_index=True,return_counts=True)):
        if n>1:
            i = slice(left,left+n)
            out[d-a] = auc(y[i],p[i])
    return out


def paired(days,span,scores,truth):
    """Columns begin with the full model; differences are full minus reduced.
    The joint bands cover the four input contrasts, per head and statistic.
    """
    a,b = span
    y = truth.astype(bool)
    aucs,terms,within = [],[],[]
    for values in scores.T:
        q,term = projection(y,values)
        terms.append(term)
        aucs.append(q)
        within.append(same_day(days,y,values,span))
    c = np.array(within).T
    supported = np.isfinite(c[:,0])
    if not supported.any() or not np.all(np.isfinite(c)==supported[:,None]):
        raise ValueError('need at least one date with both labels')
    n,k = scores.shape
    daily = np.zeros((b+1-a,2+3*k))
    np.add.at(daily[:,:1+2*k],days-a,np.column_stack((
        np.ones(n),np.array(terms).T,(scores-y[:,None])**2)))
    daily[:,1+2*k:] = np.column_stack((supported,np.nan_to_num(c)))
    point = np.array([aucs,np.mean((scores-y[:,None])**2,axis=0),c[supported].mean(0)])
    delta = point[:,:1]-point
    bands = []
    for length in (20,60):
        sim = circular_sum(daily,length,5000,74100+a+length)
        sim = sim[(sim[:,0]>0)&(sim[:,1+2*k]>0)]
        sims = np.stack([sim[:,1:1+k]/sim[:,:1]+point[0],
                         sim[:,1+k:1+2*k]/sim[:,:1],
                         sim[:,2+2*k:]/sim[:,1+2*k:2+2*k]],axis=1)
        d = sims[:,:,:1]-sims
        residual = d-delta
        sd = residual.std(0,ddof=1)
        dev = np.abs(residual)/np.where(sd>1.e-10,sd,np.inf)
        radius = sd*np.quantile(dev.max(2),.95,axis=0)[:,None]
        bands.append(np.stack([delta-radius,delta+radius],axis=2))
    return point,delta,bands,int(supported.sum())


def decisions(db,e,raw,p):
    """Use the past forecast distribution only, irrespective of future fills."""
    t = e.t
    hit = prior_quantile(t,raw[:,0],db.year[t],db)
    safe = prior_quantile(t,-raw[:,1],db.year[t],db)
    danger = prior_quantile(t,raw[:,1],db.year[t],db)
    return dict(q90=hit,avoid=safe,both=hit&safe,high=danger,
                warn75=p[:,1]>=.75,p55=p[:,0]>=.55)


def study(db):
    e = find(db)
    x,seq = features(db,e)
    out,y = labels(db,e)
    hard = play(db,e,STRESS['hard'])
    pred = {}
    blank = [[] for _ in range(db.days)]
    for tag in (*SOURCES,'reseed'):
        mode = 'complete' if tag=='reseed' else tag
        args = dict(seeds=(10711,53291),shift=211009) if tag=='reseed' else {}
        r = annual(db,e,*visible(x,seq,mode),y,out,PRIMARY,controls=False,tag=tag,**args)
        p = r.prob['joint']
        raw = r.raw['joint']
        pred[tag] = p
        choices = decisions(db,e,raw,p)
        np.testing.assert_array_equal(choices['q90'][db.year[e.t]>=2019],
            (raw[:,0]>=r.limits[:,2])[db.year[e.t]>=2019])
        for period,years in SAMPLES.items():
            span = a,b = db.span(*years)
            window = (e.t>=a)&(e.t<=b)
            for key,select in choices.items():
                if mode!='complete' and key not in ('q90','p55'):
                    continue
                use = window&select
                good = use&out.fill
                means = 100*p[good,:2].mean(0) if good.any() else [None,None]
                stress = describe(hard,use)
                emit('pbDecision',group=tag,period=period,mode=key,expected=means,
                     stress=stress.get('ev'),**describe(out,use),**blocks(e,out,use,span,20))
                if key not in ('q90','both','avoid') or period=='dev':
                    continue
                order = -raw[:,1] if key=='avoid' else raw[:,0]
                queue = instructions(db,e,select,order)
                book,detail = simulate(db,span,blank,e,queue,'dip',checks=out)
                emit('pbInputBook',group=tag,period=period,mode=key,**record(book),**detail)
        del r
    for period,years in SAMPLES.items():
        span = a,b = db.span(*years)
        good = out.fill&(e.t>=a)&(e.t<=b)
        for h in (0,1):
            scores = np.column_stack([pred[k][good,h] for k in SOURCES])
            point,diff,ci,active = paired(e.t[good],span,scores,y[good,h])
            for j,tag in enumerate(SOURCES):
                emit('pbCompareInputs',period=period,group=tag,head=h,n=good.sum(),
                     days=active,metrics=point[:,j],difference=diff[:,j],
                     ci20=ci[0][:,j],ci60=ci[1][:,j])
