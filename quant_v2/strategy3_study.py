"""Reprice B under signal-day gates only. No orders or per-security data exported."""
import json
from pathlib import Path
import sys
import traceback
import numpy as np
from entry_study import Study, BASE, training_input
from breadth_study import emit

FIELDS = 'cagr ret dd final trades win avg exposure life targets stops forced unknown loss'.split()
YEARS = tuple(range(2019, 2027))


def drawdown(path):
    return np.min(path/np.maximum.accumulate(path)-1)


def reprice(study, mask, tag):
    # Do not alter any previously placed position, the ranks, tax or sale decisions.
    original = study.cap
    study.cap = np.ascontiguousarray(np.where(mask, original, 0.), dtype=np.float64)
    try:
        study.check(tag)
        data, nav, closed = study.run(BASE, tag)
        i, j, _ = study.windows[tag]
        assert len(nav) == j-i+1 and not np.any(closed[~mask, :, 1])
        np.testing.assert_allclose(data['dd'], drawdown(np.r_[1e8, nav]), atol=1e-10)
        return data, nav, closed
    finally:
        study.cap = original


def account(study, mask, tag, key, years, detail=False):
    rec, nav, closed = reprice(study, mask, tag)
    start, end, _ = study.windows[tag]
    sig, slot = np.where(closed[:, :, 1] > 0)
    age = closed[sig, slot, 2].astype(int)
    end_t = sig + age
    assert np.all((sig >= start) & (end_t <= end) & (age >= 1))
    delta = np.zeros(len(nav)+1, dtype=int)
    np.add.at(delta, sig+1-start, 1)
    np.add.at(delta, end_t+1-start, -1)
    count = np.cumsum(delta)[:-1]
    assert not np.any((count<0) | (count>10)) and count.sum()==age.sum()
    name = 'gate/'+tag+'/'+key
    emit(name, [rec[k] for k in FIELDS] + [mask[start:end].sum(), len(np.unique(sig)),
         (count>0).sum(), len(nav), (closed[sig,slot,0] > 0).sum()])
    if not detail:
        return
    annual = []
    for yr in YEARS:
        where = np.flatnonzero(years[start:end+1] == yr)
        if not len(where):
            continue
        lo, hi = where[0], where[-1]+1
        prev = nav[lo-1] if lo else 1e8
        annual.append([yr, nav[hi-1]/prev-1, drawdown(np.r_[prev,nav[lo:hi]]),
                       (years[sig+1]==yr).sum(), (count[lo:hi]>0).sum(), nav[hi-1]/1e8])
    np.testing.assert_allclose(np.prod([1+r[1] for r in annual]), rec['final']/1e8)
    emit(name+'/years', annual)
    if tag=='full':
        ends = [k-start for k in range(start, end+1)
                if k==end or study.dates[k][:6] != study.dates[k+1][:6]]
        emit(name+'/monthly', nav[ends]/1e8)


def regions(a, b):
    """Ex-ante regime labels. One union, no stacking and no second chance entries."""
    weak = (a >= .50) & (b <= .35)
    center = (a >= .60) & (a < .70) & (b >= .50) & (b < .65)
    broad = (a >= .70) & (b < .65)
    return weak, center, broad


def analyze(study, a, b, real=True):
    start, end, _ = study.windows['full']
    times = np.arange(len(a))
    years = np.array([int(x[:4]) for x in study.dates])
    active = (times >= start) & (times < end)
    assert np.isfinite([a[active], b[active]]).all()
    base = active & (a >= .5)
    assert np.array_equal(base[active],study.cap[active] > 0)
    weak, center, broad = regions(a,b)
    selected = active & (weak | center | broad)
    assert not (selected & ~base).any()
    config = dict(B=base, A=weak & base, AB=(weak | center) & base, S3=selected)
    if real:
        assert base.sum()==984 and selected.sum()==204
    record = {}
    for key, mask in config.items():
        for tag in ('full','select','check','eval','ytd'):
            account(study, mask, tag, key, years, tag=='full')
        rec, nav, trades = reprice(study,mask,'full')
        record[key] = trades[:,:,1] > 0
        old = study.cap
        try:
            study.cap = np.ascontiguousarray(np.where(mask, old, 0.))
            vals = []
            for opt in [dict(slip=.0015),dict(lag=2),dict(cut=1.)]:
                result = study.run(BASE, 'full', **opt)[0]
                vals.append([result[f] for f in ('cagr','dd','trades','win','avg','final')])
            emit('stress/'+key, vals)
        finally:
            study.cap = old
        if key not in ('B','S3'):
            continue
        t, rank = np.where(record[key])
        r = trades[t,rank,0]
        if key=='B' and real:
            np.testing.assert_allclose([rec['trades'],rec['win'],rec['avg'],rec['dd'],rec['final']],
                                       [929,460/929,.018574286,-.191608038,489430961.0849048],rtol=1e-6)
            assert selected[t].sum()==164 and (r[selected[t]]>0).sum()==119
        # A takes precedence in A/C intersections. All groups are mutually exclusive.
        by_group = []
        for part in (weak,center,broad & ~weak,~selected):
            keep = part[t]
            v = r[keep]
            by_group.append([len(v),len(np.unique(t[keep])),(v>0).sum(),
                             v.mean() if len(v) else None,np.median(v) if len(v) else None])
        assert sum(z[0] for z in by_group)==len(t)
        emit('attribution/'+key,by_group)
        # Daily mark-to-market peak and trough, counts for year-end positions.
        path = np.r_[1e8,nav]
        dd = path / np.maximum.accumulate(path)-1
        low = int(np.argmin(dd))
        top = int(np.flatnonzero(path[:low+1]==path[:low+1].max())[-1])
        recovered = np.flatnonzero(path[low:]>=path[top])
        at = lambda k: study.dates[start+max(0,k-1)]
        emit('drawdown/'+key,[at(top),at(low),at(low+recovered[0]) if len(recovered) else None,
                              dd[low],(trades[:,:,1]==6).sum(),np.median(r) if len(r) else None])
        # Count reallocated orders in the S3 portfolio by signal day and original rank.
        if key=='S3':
            original = record['B'] & selected[:,None]
            new = record['S3']
            emit('overlap',[original.sum(),new.sum(),(original & new).sum(),
                            (original & ~new).sum(),(new & ~original).sum()])
            emit('years/parts',[[yr,(selected & (years==yr)).sum(),len(np.unique(t[years[t]==yr])),
                                  (years[t]==yr).sum(), (r[years[t]==yr]>0).sum(),
                                  r[years[t]==yr].mean() if (years[t]==yr).any() else None]
                                 for yr in YEARS])
    print('S3_REPLAY_OK',flush=True)


def test():
    a=np.array([.49,.50,.599,.60,.699,.70,.71,.8,.70,.69])
    b=np.array([.35,.35,.55,.50,.65,.65,.64,.35,.40,.49])
    x,y,z=regions(a,b)
    np.testing.assert_equal(np.flatnonzero(x|y|z),[1,3,6,7,8])
    np.testing.assert_equal(np.flatnonzero(x&z),[7])
    np.testing.assert_allclose(drawdown(np.array([1.,1.5,1.2,2.])), -.2)
    d=np.arange('2018-12-01','2026-12-12',dtype='datetime64[D]')
    dates=[str(x).replace('-','') for x in d[np.is_busday(d)]]
    n=len(dates)
    bars=np.tile([1,100,100,102,98,100],(n,10,1)).astype(float)
    ranks=np.tile(np.arange(10,dtype=np.int32),(n,1))
    atr=np.full((n,10),.03)
    cap=np.ones(n)
    study=Study(bars,dates,ranks,atr,cap)
    mask=np.zeros(n,bool)
    mask[[study.windows['full'][0],study.windows['full'][0]+5]]=True
    rec,nav,_=reprice(study,mask,'full')
    assert rec['trades']==10 and rec['life']==20 and np.all(study.cap==1)
    assert reprice(study,mask & False,'full')[0]['trades']==0


if __name__=='__main__':
    try:
        test()
        if sys.argv[1:]!=['--test']:
            study=Study(*training_input())
            days,_,meta=json.loads(Path('days.json').read_text())
            lookup={row[0]:j for j,row in enumerate(meta)}
            assert study.dates==days
            a,b=np.load('market.npy')[[lookup[d] for d in days],:2].T
            analyze(study,a,b)
    except Exception as exc:
        print('S3_REPLAY_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
