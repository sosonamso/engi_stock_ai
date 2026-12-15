"""Can a within-day ranking loss add value to an already frozen B shortlist?

A separate portfolio comparison keeps the ORIGINAL market MLP dates unchanged.
Pairwise logits are ranking scores only and never interpreted as probabilities.
"""
import numpy as np
from .network import sigmoid, softplus, SEEDS
from .shortlist import model, prepare, make_tables, train_years, normalize
from .stages import gated, low_atr
from .hybrid import date_series, ranked_rows, randomized
from .contest import accounts, paired_intervals
from .research import fit_years, context
from .evaluate import emit, resample
from .vintage import COMPARE
from .data import HOLD


def paired_loss(logits,y):
    """Within each B list weight ordered pairs by capped realized return gap.

    Day weights sum to one. Tied returns do not contribute. Missing outcomes
    remove the entire day at training only. Each ordered pair is counted once.
    """
    n = len(y)
    assert y.shape == (n,10) and logits.shape==(n*10,4) and np.isfinite(y).all()
    score = logits[:,0].reshape(n,10)
    gap = score[:,:,None]-score[:,None,:]
    weight = np.clip(y[:,:,None]-y[:,None,:],0,.30)
    weight /= np.maximum(weight.sum((1,2),keepdims=True),1.e-12)*n
    loss = np.sum(weight*softplus(-gap))
    slope = -weight*sigmoid(-gap)
    gradient = np.zeros_like(logits)
    gradient[:,0] = (slope.sum(2)-slope.sum(1)).ravel()
    return loss,gradient


def fit_rank(m,x,y,bars=None,epochs=8,batch=38,lr=.002):
    def step(indices,update=False):
        rows = (10*indices[:,None]+np.arange(10)).ravel()
        out,cache = m.forward(x[rows],None if bars is None else bars[rows],training=update)
        loss,grad = paired_loss(out,y[indices])
        if update:
            m.update(m.backward(cache,grad),lr*(1 if epoch<epochs*.65 else .35))
        return loss

    assert len(y)*10 == len(x)
    sample = np.arange(min(len(y),96))
    loss = [step(sample)]
    for epoch in range(epochs):
        perm = m.rng.permutation(len(y))
        for i in range(0,len(y),batch):
            step(perm[i:i+batch],True)
        if epoch == 0 or epoch+1 == epochs:
            loss.append(step(sample))
    assert np.isfinite(loss).all()
    return loss


def ranks_by_year(db,table,kinds=('linear','mlp','lstm','gru'),years=range(2019,2027),
                  seeds=SEEDS,epochs=8,trace=True):
    result = {k: np.full_like(table.y,np.nan) for k in kinds}
    days = table.t[::10]
    y = table.y.reshape(-1,10)
    assert np.array_equal(np.repeat(days,10),table.t)
    for year in years:
        first = np.flatnonzero(db.year==year)[0]
        use = (days+HOLD<first) & np.isfinite(y).all(1)
        train = np.repeat(use,10)
        test = db.year[table.t]==year
        assert table.t[train].max()+HOLD<first<=table.t[test].min()
        a,b = normalize(table.x[train],table.x[test])
        tr,te = normalize(table.seq[train],table.seq[test])
        for kind in kinds:
            losses,scores = [],[]
            for seed in seeds:
                m = model(kind,seed,a.shape[1],tr.shape[1:])
                sequence = kind in ('lstm','gru')
                loss = fit_rank(m,a,y[use],tr if sequence else None,epochs=epochs,
                                lr=.006 if kind=='linear' else .002)
                losses.append(loss)
                scores.append(m.forward(b,te if sequence else None)[0][:,0])
            result[kind][test] = np.mean(scores,axis=0)
            if trace:
                emit('learn',task='rank',mode=kind,year=year,n=train.sum(),days=use.sum(),
                     last=db.dates[table.t[train].max()+HOLD],first=db.dates[table.t[test].min()],
                     predicted=test.sum(),dims=a.shape[1],channels=tr.shape[-1] if sequence else 0,
                     params=sum(x.size for x in m.params),seeds=list(seeds),loss=losses)
    return result


def diagnostics(db,table,scores,calendars):
    per_day = {k:date_series(db,table,s) for k,s in scores.items()}
    for w in ('main','full','early','pre','late'):
        first,last = db.span(*COMPARE[w])
        period = (np.arange(db.days)>=first)&(np.arange(db.days)+HOLD<=last)
        for name,mask in calendars.items():
            valid = mask & period
            for k,v in per_day.items():
                m = v[valid]
                emit('pairInside',calendar=name,period=w,mode=k,n=np.isfinite(m).sum(0),
                     values=np.nanmean(m,0))
        if w not in ('main','full'):
            continue
        for block in (20,60):
            labels,means,draws = [],[],[]
            for name,mask in calendars.items():
                if name=='breadth':
                    continue
                for k,v in per_day.items():
                    for j,metric in ((4,'return'),(5,'win')):
                        ref = [('B5',v[:,j])]
                        if k.startswith('rank_') and k[5:] in per_day:
                            ref.append((k[5:],v[:,j]-per_day[k[5:]][:,j]))
                        for control,values in ref:
                            a = np.where(mask,values,np.nan)[first:last-HOLD+1]
                            labels.append((name,k,control,metric))
                            means.append(np.nanmean(a))
                            with np.errstate(divide='ignore',invalid='ignore'):
                                draws.append(resample(np.nan_to_num(a),block)/resample(np.isfinite(a)*1.,block))
            for (calendar,k,ref,metric),r in zip(labels,paired_intervals(means,draws)):
                emit('pairStats',period=w,calendar=calendar,mode=k,control=ref,metric=metric,block=block,**r)


def duel(db):
    top = prepare(db)
    table,_ = make_tables(db,top)
    old,_,_ = fit_years(db,[('ctx',context,(64,32,16),3,False)],first=2019)
    p = old['ctx'][:,0]
    legacy = np.array([bool(row) and max(p[row])>=.60 for row in top])
    calendars = {'all':np.ones(db.days,bool),'legacy':legacy,
                 'breadth':db.breadth[:,0]-db.breadth[:,1]>=.20}
    pred,_,_ = train_years(db,table,('mlp','lstm','gru'))
    scores = {k:q[:,0] for k,q in pred.items()}
    for k,q in ranks_by_year(db,table).items():
        scores['rank_'+k] = q
    diagnostics(db,table,scores,calendars)
    orders = {'B':top,'B5':[list(r[:5]) for r in top],
              'safe':low_atr(db,top),'atr5':low_atr(db,top,5)}
    for k,q in scores.items():
        orders[k] = ranked_rows(table,q,db.days)
    for name,mask in calendars.items():
        for k,rows in orders.items():
            selected = gated(rows,mask)
            accounts(db,k,selected,'duel_'+name,targets=name=='legacy' and k in ('B5','lstm','rank_lstm'))
            if (name,k) in [('all','rank_lstm'),('legacy','lstm'),('legacy','rank_lstm')]:
                randomized(db,top,selected,name+'_'+k)
