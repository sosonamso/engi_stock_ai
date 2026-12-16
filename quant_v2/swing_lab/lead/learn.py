"""Paired comparison of temporal models with / without leadership context."""
import numpy as np
from ..evaluate import emit
from ..shortlist import prepare
from ..stages import low_atr
from ..pullback.inputs import paired, decisions
from ..pullback.evidence import prior_quantile
from ..pullback.outcomes import PRIMARY, play
from ..pullback.report import STRESS, modelstats
from ..pullback.walk import labels, annual
from .signals import original, leadership, retests, coils, inverse
from .context import aligned, special
from .forms import benchmark, cash
from .statistics import (PERIODS, YEARS, event_summary, observed, samples, contrast)

REPEAT = dict(seeds=(10711,53291),shift=211009)
EVAL = ('test','dev','whole')


def policies(db,setup,r):
    e,raw,p = r.e,r.raw['joint'],r.prob['joint']
    out = decisions(db,e,raw,p)
    out['new'] = out['q90'] & setup.masks['quiet']
    out['cal40'] = p[:,0]>=.40
    out['warn70'] = p[:,1]>=.70
    out['profit'] = prior_quantile(e.t,raw[:,2],db.year[e.t],db)
    out['linear'] = prior_quantile(e.t,r.raw['linear'][:,0],db.year[e.t],db)
    out['frozen'] = r.frozen[:,0]>=r.freeze_limits[2]
    out['all'] = np.isfinite(p[:,0])
    return out


def responses(db,setup,r,tag):
    e,raw,p = r.e,r.raw['joint'],r.prob['joint']
    flags = policies(db,setup,r)
    assert np.array_equal(flags['q90'][db.year[e.t]>=2019],
                          (raw[:,0]>=r.limits[:,2])[db.year[e.t]>=2019])
    hard = play(db,e,STRESS['hard'])
    short = play(db,e,STRESS['stop3'])
    for pr,years in {**{k:PERIODS[k] for k in EVAL},**YEARS}.items():
        span = db.span(*years)
        dates, out = observed(e,r.out,span)
        inside = dates & out.mature
        if pr in EVAL:
            modes = ['joint','cnn','lstm','gru','linear','mlp','mean']
            if pr=='test':
                modes += ['frozen']
            for k in modes:
                for j in (range(4) if k in ('joint','linear') else [0]):
                    emit('ldForecast',group=tag,period=pr,mode=k,head=j,**modelstats(r,inside,k,j))
        for k,mask in flags.items():
            if pr not in EVAL and k not in ('q90','p55'):
                continue
            if k=='frozen' and pr!='test':
                continue
            valid = inside & mask & r.out.fill
            pred = r.frozen if k=='frozen' else r.prob['linear'] if k=='linear' else p
            mean = 100*pred[valid,:3].mean(0) if valid.any() else [None,None,None]
            high = event_summary(e,hard,mask,span,ci=False)
            cut = event_summary(e,short,mask,span,ci=False)
            base = event_summary(e,r.out,mask,span,ci=pr in EVAL)
            assert base['n']==high['n']==cut['n']
            emit('ldPolicy',group=tag,period=pr,mode=k,estimated=mean,hard=high.get('ev'),
                 stop3=cut.get('ev'),stop3Hit=cut.get('hit'),**base)
        if pr in EVAL:
            for k in ['q90','both','linear']:
                emit('ldNeuralMatch',group=tag,period=pr,mode=k,
                     **contrast(samples(e,r.out,flags[k],span),span))
    return flags


def compare(db,group,e,pred,out,y):
    for name in EVAL:
        span = db.span(*PERIODS[name])
        window, res = observed(e,out,span)
        good = window & res.fill
        for j in (0,1,2):
            z = np.column_stack([p[good,j] for p in pred.values()])
            point,delta,ci,active = paired(e.t[good],span,z,y[good,j])
            for i,k in enumerate(pred):
                emit('ldCompare',group=group,period=name,mode=k,head=j,n=good.sum(),
                     days=active,metrics=point[:,i],diff=delta[:,i],
                     ci20=ci[0][:,i],ci60=ci[1][:,i])


def train(db,source,grid,seq,name,refs,top,low,portfolio=True):
    e = source.e
    out,y = labels(db,e)
    predictions = {}
    for tag,x in grid.items():
        cfg = REPEAT if tag.endswith('Fresh') else {}
        r = annual(db,e,x,seq,y,out,PRIMARY,tag=tag,**cfg)
        choices = responses(db,source,r,tag)
        predictions[tag] = r.prob['joint']
        if not cfg and tag not in ('old','padded'):
            predictions[tag+'Linear'] = r.prob['linear']
        if portfolio and tag not in ('old','padded'):
            for key in ['q90','both','p55','linear']:
                order = r.raw['linear' if key=='linear' else 'joint'][:,0]
                cash(db,refs,top,low,tag,source,choices[key],order,out,case=key,prefix='ldNeuralBook')
        del r
    compare(db,name,e,predictions,out,y)


def study(db):
    tr = leadership(db)
    top = prepare(db)
    low = low_atr(db,top)
    refs = benchmark(db,top,low,prefix='ldLearnBase')
    base = original(db,tr)
    arrays,seq = aligned(db,tr,base)
    grid = dict(context=arrays['context'],padded=arrays['padded'],old=arrays['old'],
                contextFresh=arrays['context'])
    train(db,base,grid,seq,'legacy',refs,top,low)
    del arrays,grid,seq,base
    for k,setup in [('retest',retests(db,tr,inverse(db))),('coil',coils(db,tr))]:
        x,seq = special(db,tr,setup)
        train(db,setup,{k:x,k+'Fresh':x},seq,k,refs,top,low)
