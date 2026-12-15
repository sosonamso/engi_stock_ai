"""Only the allowed day changes. No stock-level sort, weights or exit tuning."""
import numpy as np
from .contest import accounts, quality, date_diagnostics
from .evaluate import emit
from .shortlist import KINDS, prepare, make_tables, train_years, blend, calibrate, fold
from .stages import gated, low_atr
from .overlap import isolated
from .network import SEEDS
from .research import fit_years,context


def calendar_mask(db,table,p,method):
    out = np.zeros(db.days,bool)
    if method=='raw':
        out[table.t] = p>=.60
    elif method=='decile':
        for year in range(2022,2027):
            past,now = fold(db,table,year)
            hist = p[past][np.isfinite(p[past])]
            out[table.t[now]] = p[now]>=np.quantile(hist,.90)
    else:
        raise ValueError('unknown selector')
    return out


def gate(db):
    top = prepare(db)
    safe = low_atr(db,top)
    _,table = make_tables(db,top)
    pred,seeds,prior = train_years(db,table,KINDS+('lstm_scramble','gru_scramble'))
    pred['ensemble'] = blend([pred[k] for k in ('mlp','cnn','lstm','gru')])
    probs = {k:v[:,0] for k,v in pred.items()}
    date_diagnostics(db,table,probs)
    for name,prob in probs.items():
        quality(db,table,name,prob,prior,'date')
        mask = calendar_mask(db,table,prob,'raw')
        accounts(db,name,gated(safe,mask),'date',targets=True)
        if 'scramble' not in name:
            cp = calibrate(db,table,prob)
            quality(db,table,name+'_cal',cp,prior,'date',since=2022)
            accounts(db,name+'_cal',gated(safe,calendar_mask(db,table,cp,'raw')),'date',since=2022)
            accounts(db,name+'_freq',gated(safe,calendar_mask(db,table,prob,'decile')),'date',since=2022)
            accounts(db,name+'_solo',gated(safe,isolated(mask)),'date',brief=True)
        if name in seeds:
            for seed,p in zip(SEEDS,seeds[name]):
                accounts(db,name+'_'+str(seed),gated(safe,calendar_mask(db,table,p,'raw')),'date',brief=True)
    # Original timing rule: train on all candidates, then use the maximum of B.
    old,_,_ = fit_years(db,[('ctx',context,(64,32,16),3,False)],first=2019)
    p = old['ctx'][:,0]
    raw = np.array([max(p[r]) if r else -1 for r in top])
    breadth = db.breadth[:,0]-db.breadth[:,1] >= .20
    for key,ordr in [('B',top),('safe',safe),('legacy',gated(safe,raw>=.60)),
                     ('breadth',gated(safe,breadth))]:
        accounts(db,key,ordr,'date',targets=True)
    # Place a like-for-like univariate date ranking alongside the basket model.
    # The maximum individual probability is NOT a calibrated basket likelihood.
    from .diagnostics import auc
    for a in (2019,2022):
        lo,hi = db.span(a,2026)
        eligible = (table.t>=lo)&(table.t+20<=hi)&np.isfinite(table.y)
        dates = table.t[eligible]
        y = table.y[eligible]
        emit('timeControl',period=str(a),n=len(y),legacy=auc(y,raw[dates]),
             breadth=auc(y,db.breadth[dates,0]-db.breadth[dates,1]))
