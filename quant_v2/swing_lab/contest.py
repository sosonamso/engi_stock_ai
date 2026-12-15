"""Calendar-dependent comparisons for the timing and conditional stock studies."""
import numpy as np
from .account import BASE
from .diagnostics import auc, spearman
from .evaluate import emit, interval, resample, weights, WINDOWS
from .stages import STAGES, execute, describe
from .vintage import COMPARE

PERIODS = ('main','full','early','pre','late',*[str(i) for i in range(2019,2027)])
DETAILED = ('main','full','pre','early')


def accounts(db, name, orders, task, targets=False, since=2019, brief=False):
    for period in (('main','full') if brief else PERIODS):
        years = COMPARE[period]
        if years[0] < since:
            continue
        start,end = db.span(*years)
        focus = period in ('main','full') and not brief
        for target in (['all15','all13','all10'] if targets and focus else ['all15']):
            for test in (['std','mature','hard','late','cost'] if focus and target=='all15' else ['std']):
                rule = STAGES[target]
                r = execute(db,orders,period,test,rule)
                data = describe(db,r,period in DETAILED and test=='std' and not brief,rule)
                emit('result', task=task, mode=name, period=period, test=test, exitRule=target,
                     signalDays=sum(bool(row) for row in orders[start:end]),**data)


def parameter_free(y, z):
    if not len(y):
        return dict(n=0)
    return dict(n=len(y),pred=100*z.mean(),win=100*(y>0).mean(),avg=100*y.mean(),
                tail=100*(y<=-.08).mean())


def quality(db, table, mode, p, prior, task, since=2019):
    # Pooled statistics are descriptive. Within-day stock ability is checked apart.
    for w in PERIODS:
        if COMPARE[w][0] < since:
            continue
        a,b = db.span(*COMPARE[w])
        eligible = (table.t>=a)&(table.t<=b)&np.isfinite(p)
        valid = eligible & np.isfinite(table.y) & (table.t+20 <= b)
        y,z = table.y[valid],p[valid]
        if not len(y):
            continue
        flags = [z>=.60]
        if w in DETAILED:
            flags.extend([(z>=j)&(z<k) for j,k in zip([0,.4,.45,.5,.55,.6,.7],[.4,.45,.5,.55,.6,.7,1.01])])
        emit('prob',task=task,mode=mode,period=w,possible=eligible.sum(),usable=valid.sum(),
             auc=auc(y,z),ic=spearman(y,z),brier=((z-(y>0))**2).mean(),
             prior=((prior[valid]-(y>0))**2).mean(),all=parameter_free(y,z),
             groups=[parameter_free(y[flag],z[flag]) for flag in flags])


def paired_intervals(means, draws):
    """Standardized simultaneous 95% intervals for one declared family."""
    center = np.array(means)
    x = np.column_stack(draws)
    ok = np.isfinite(x).all(1)
    assert ok.sum() >= 3800 and np.isfinite(center).all()
    sd = x[ok].std(0)
    cutoff = np.percentile(np.max(np.abs((x[ok]-center)/np.maximum(sd,1.e-12)),axis=1),95)
    return [dict(value=c,ci=interval(x[:,j]),sim=[c-cutoff*s,c+cutoff*s])
            for j,(c,s) in enumerate(zip(center,sd))]


def resampled_auc(y, p, periods):
    """Weighted AUC under common date resampling, with exact tie handling."""
    order = np.argsort(p,kind='stable')
    sorted_p = p[order]
    first = np.r_[0,1+np.flatnonzero(sorted_p[1:]!=sorted_p[:-1])]
    yw = (y[order]>0)[None,:]
    output = []
    for i in range(0,len(periods),256):
        w = periods[i:i+256,order]
        up = np.add.reduceat(w*yw,first,axis=1)
        down = np.add.reduceat(w*(~yw),first,axis=1)
        pairs = (up*(np.cumsum(down,axis=1)-.5*down)).sum(1)
        with np.errstate(invalid='ignore',divide='ignore'):
            output.append(pairs/(up.sum(1)*down.sum(1)))
    return np.concatenate(output)


def date_diagnostics(db, table, scores):
    for w in ('main','full'):
        a,b = db.span(*COMPARE[w])
        ok = (table.t>=a)&(table.t+20<=b)&np.isfinite(table.y)
        y = table.y[ok]
        for block in (20,60):
            reps = weights(b-a+1,block)[:,(table.t[ok]-a)//block]
            estimates = {k:auc(y,z[ok])for k,z in scores.items()}
            draws = {k:resampled_auc(y,z[ok],reps)for k,z in scores.items()}
            pairs = [(k,None)for k in scores]
            pairs += [(k,'mlp') for k in ('lstm','gru','cnn','ensemble')]
            pairs += [(k,k+'_scramble') for k in ('lstm','gru')]
            values = [estimates[k]-(estimates[j]if j else .5)for k,j in pairs]
            diffs = [draws[k]-(draws[j]if j else .5)for k,j in pairs]
            for (k,j),result in zip(pairs,paired_intervals(values,diffs)):
                emit('timeAuc',period=w,block=block,mode=k,control=j or 'chance',n=len(y),**result)
