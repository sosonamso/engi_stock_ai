"""Calendar-block uncertainty for paired samples, with explicit coverage."""
from dataclasses import replace
import numpy as np

from ..pullback.metrics import blocks, describe
from ..pullback.outcomes import play, PRIMARY
from ..rebuild.validation import circular_sum
from ..evaluate import emit

PERIODS = dict(test=(2024,2026), dev=(2019,2023), whole=(2019,2026), early=(2016,2018))
YEARS = {str(v):(v,v) for v in range(2019,2027)}


def observed(e, out, span, maturity=10):
    """No partly observed outcomes, even when a barrier has already fired."""
    a,b = span
    ok = (e.t>=a) & (e.t<=b)
    seen = out.mature & (e.t+maturity<=b)
    return ok, replace(out,mature=seen,fill=out.fill & seen)


def event_summary(e,out,mask,span,days=10,ci=True):
    inside, res = observed(e,out,span,days)
    use = inside & mask
    filled = use & res.fill
    data = describe(res,use)
    n = int(data['n'])
    if n:
        d, cnt = np.unique(e.t[filled],return_counts=True)
        data['active'] = len(d)
        data['maxDay'] = cnt.max()
        data['orderEV'] = 100*res.net[filled].sum()/data['completed']
        if ci:
            for size in (20,60):
                s = blocks(e,res,use,span,size)
                data.update({key+str(size):v for key,v in s.items() if key.endswith('CI')})
    return data


def samples(e,out,choice,span,days=10):
    """Daily sufficient statistics for absolute and within-day comparisons."""
    inside, res = observed(e,out,span,days)
    filled = inside & res.fill
    a,b = span
    z = np.zeros((b-a+1,6))
    is_pick = choice[filled].astype(float)
    r = res.net[filled]
    w = res.hit[filled].astype(float)
    np.add.at(z,e.t[filled]-a,np.column_stack([np.ones(len(w)),w,r,is_pick,is_pick*w,is_pick*r]))
    return z


def contrast(z, span, block=20, reps=5000):
    """Selected vs all on the same dates and vs other fills (not all dates comparable)."""
    alt = (z[:,0] > z[:,3]) & (z[:,3] > 0)
    weights = z[:,3:4]/np.maximum(z[:,:1],1.)
    excess = z[:,4:]-weights*z[:,1:3]
    other = (z[:,1:3]-z[:,4:])/np.maximum(z[:,:1]-z[:,3:4],1.)
    matched = z[:,4:] - z[:,3:4]*other
    x = np.column_stack([z[:,3],excess,alt*z[:,3],matched*alt[:,None]])
    result = dict(n=z[:,3].sum(),distinct=alt.sum(),matched=x[:,3].sum())
    draws = circular_sum(x,block,reps,14901+span[0]+block)
    for j,label in [(0,'all'),(3,'other')]:
        ok = draws[:,j]>0
        if x[:,j].sum()>0:
            result[label] = 100*x[:,j+1:j+3].sum(0)/x[:,j].sum()
            if ok.sum() >= .90*reps:
                result[label+'CI'] = np.percentile(
                    100*draws[ok,j+1:j+3]/draws[ok,j:j+1],[2.5,97.5],axis=0)
    return result


def family_bounds(name, bank, span, block=20):
    """Joint 95% bands for the prespecified portfolio of signal definitions.
    Use the same resampled calendar blocks for all signals and both estimands.
    """
    labels = list(bank)
    z = np.stack([bank[k] for k in labels],axis=-1)
    total = z.sum(0)
    valid = ((z[:,0]>0).sum(0)>=20) & (total[0]>=30)
    reps = 5000
    boot = circular_sum(z.reshape(len(z),-1),block,reps,8159+block+span[0]).reshape(reps,3,-1)
    valid &= (boot[:,0]>0).mean(0)>=.99
    if not valid.any():
        return
    good = (boot[:,0,valid]>0).all(1)
    point = 100*total[1:,valid]/total[0,valid]
    sim = 100*boot[good][:,1:,valid]/boot[good][:,:1,valid]
    sd = sim.std(axis=0,ddof=1)
    crit = np.quantile((abs(sim-point)/np.maximum(sd,1.e-9)).max((1,2)),.95)
    for i,key in enumerate(np.array(labels)[valid]):
        emit('ldFamily',period=name,block=block,mode=str(key),estimates=int(2*valid.sum()),
             point=point[:,i],lo=point[:,i]-crit*sd[:,i],hi=point[:,i]+crit*sd[:,i],
             reps=good.sum())


def alternatives(db,e):
    return dict(stop3=(replace(PRIMARY,stop=.03),None),stop5=(replace(PRIMARY,stop=.05),None),
                plain8=(replace(PRIMARY,reclaim=False),None),
                long12=(replace(PRIMARY,gain=.12,stop=.05,days=20),None),
                hard=(replace(PRIMARY,slip=.002,through=.002,extra_stop=.002,cut=1.),None),
                late=(replace(PRIMARY,lag=2),None),
                cap0=(replace(PRIMARY,cap=0.),None),
                fixed6=(replace(PRIMARY,reclaim=False,gain=.06,stop=.03),None))


def variant(db,e,choice,tag,rule,key,*,line=None):
    out = play(db,e,rule,support=line)
    for pr in ('test','dev','whole'):
        span = db.span(*PERIODS[pr])
        emit('ldChange',group=tag,period=pr,mode=key,
             **event_summary(e,out,choice,span,rule.maturity))
