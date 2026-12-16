"""Anonymous, as-of chart replication and event study denominators."""
from types import SimpleNamespace
import json
import numpy as np
import b_web
import swing_scores
from ...data import O,C,H,L,SEG,FEE
from ...evaluate import emit
from ..statistics import period
from .hold_points import load_check

TRACE=('20261123','20261127')
DATES=dict(main='main',before=('20220101','20231231'),recent='test',middle=('20240101','20251231'),
          **{str(y):(str(y)+'0101',str(y)+'1231') for y in range(2022,2027)})
HORIZONS=(1,2,3,5,10)
BENCHMARK=90
CHART=94


def restore(store,key,root):
    """Read-only; no model training, ranking or writing in the credentialed step."""
    import b_tracking
    load_check(store,key,root)
    cached=store.read(b_web.BUNDLE+'2026',key)
    m=json.loads(cached['model.json'])
    if m['year']!='2026' or m['last'][:4]>='2026' or m['days']<1000:raise ValueError('cutoff')
    if m['schema']!=b_web.fs.SCHEMA or m['version']!=b_web.VERSION:raise ValueError('version')
    archive=json.loads(store.read(b_tracking.PREFIX+'20261216',key)['track.json'])
    if archive['version']!=b_tracking.VERSION:raise ValueError('tracking')
    dates={q['date']:[int(q['timely']),int(q['allow'])] for q in b_tracking.public_days(archive['days'])}
    v={k:m[k] for k in ('weights','last','days')}
    v['schedule']=dates
    (root/'tape_check.json').write_text(json.dumps(v,allow_nan=False))


def distances(db,t,k):
    """Next and following sessions independently of eligibility at entry."""
    bars=[db.tape[db.lut[np.minimum(t+j,db.days-1),k]] for j in (0,1,2)]
    today,one,two=bars
    ok=(t+1<db.days)&(today[:,SEG]==one[:,SEG])
    both=ok&(t+2<db.days)&(today[:,SEG]==two[:,SEG])
    def ratio(a,b,valid):
        return np.where(valid,(a/np.where(valid,b,1)-1)*100,np.nan)
    return dict(gap=ratio(one[:,O],today[:,C],ok),cc=ratio(one[:,C],today[:,C],ok),
       oc=ratio(one[:,C],one[:,O],ok),oh=ratio(one[:,H],one[:,O],ok),
       ol=ratio(one[:,L],one[:,O],ok),next=ratio(two[:,C],one[:,C],both),
       total=ratio(two[:,C],today[:,C],both))


def tail(v):
    return int((v>=8-1.e-8).sum())


def trace(db,t,pts,sl):
    d=distances(db,np.full(len(pts),t,int),db.sid[sl])
    out={}
    for label,mask in [('high',pts>=BENCHMARK),('exact',pts==CHART)]:
        j=mask&np.isfinite(d['total'])
        cell={'n':j.sum()}
        if j.sum()>=10:
            cell.update({k:tail(d[k][j]) for k in ('cc','oc','oh','next','total')})
        out[label]=cell
    return out


def transitions(db,t,points,mon):
    """Information available only after the following close. Do not use as a signal at T."""
    k=db.sid[db.sl(t)]
    after=mon.index[db.lut[t+1,k]]
    same=after>=0
    p=mon.points[np.maximum(after,0)]
    was=points>=BENCHMARK
    out={}
    for key,mask in [('hi',was),('chart',points==CHART)]:
        if mask.sum()<10:continue
        nxt=mask&same
        out[key]=dict(outside=(mask&~same).sum(),noScore=(nxt&(p<0)).sum(),
            down=(nxt&(p>=0)&(p<points)).sum(),down10=(nxt&(p>=0)&(p<=points-10)).sum(),
            keep=(nxt&(p>=BENCHMARK)).sum())
    return out


def inspect(db,mon):
    """Public results never include name-level observations or orders."""
    stamp=json.loads((db.root/'tape_check.json').read_text())
    table=json.loads((db.root/'score_check.json').read_text())
    weights=np.asarray(stamp['weights'])
    ref=db.coefficients[2026,'B']
    assert weights.shape==(250,) and np.isfinite(weights).all()
    seen=correct=positions=gates=covered=last60=0
    high_rows=0
    all_dates=np.flatnonzero(db.year==2026)
    for t in all_dates:
        sl=db.sl(t)
        x=db.x[sl]
        regime=swing_scores.regime(x)
        raw=b_web.design(x)@weights
        z=np.searchsorted(table['edges'],raw)
        pts=np.array([table['stats'].get(f'{regime}-{i}',[-1])[0] for i in z])
        ranked=np.lexsort((-x[:,44],-raw))
        agree=pts==mon.points[sl]
        seen+=len(raw)
        covered+=int((pts>=0).sum())
        correct+=int(agree.sum())
        positions+=int((mon.rank[sl][ranked]==np.arange(1,len(raw)+1)).sum())
        gates+=int(mon.regime[t]==regime and db.allowed[t]==(regime>=3))
        if t>=db.days-60:last60+=int(agree.sum())
        high_rows+=int((pts>=BENCHMARK).sum())
        day=db.dates[t]
        if TRACE[0]<=day<=TRACE[1]:
            timely,allowed=stamp['schedule'][day]
            assert allowed==int(db.allowed[t])
            emit('rsTapeDate',date=day,eligible=len(raw),same=agree.sum(),
                 above20=100*db.breadth[t,0],above60=100*db.breadth[t,1],allowed=allowed,
                 archivedInTime=timely,withScore=(pts>=0).sum(),noScore=(pts<0).sum(),
                 over90=(pts>=BENCHMARK).sum(),at94=(pts==CHART).sum(),
                 transitions=transitions(db,t,pts,mon),**trace(db,t,pts,sl))
    emit('rsTapeProof',year=2026,through=db.dates[-1],start=db.dates[all_dates[0]],modelLast=stamp['last'],
         trainDays=stamp['days'],eligible=seen,scored=covered,matching=correct,ranks=positions,gates=gates,
         sessions=len(all_dates),high=high_rows,coefEqual=int(np.allclose(weights,ref,rtol=1.e-8,atol=1.e-10)),
         recent=last60,final60=db.ptr[-1]-db.ptr[-61])
    assert seen==correct==positions and gates==len(all_dates)


def ages(db,i,high):
    latest=np.full(db.lut.shape[1],-10000,int)
    lag=np.full(len(i),-1,int)
    t=db.t[i];k=db.sid[i]
    change=np.flatnonzero(np.r_[True,t[1:]!=t[:-1],True])
    for a,b in zip(change[:-1],change[1:]):
        keys=k[a:b]
        lag[a:b]=t[a]-latest[keys]
        latest[keys[high[a:b]]]=t[a]
    assert (lag>=1).all()
    return lag


def events(db,mon):
    i=np.flatnonzero(db.year[db.t]>=2022)
    t,k=db.t[i],db.sid[i]
    v=mon.points[i]
    old=np.where(t>=1,mon.index[db.lut[t-1,k]],-1)
    before=np.where(old>=0,mon.points[np.maximum(0,old)],-1)
    now=v>=BENCHMARK
    prior=before>=BENCHMARK
    d=ages(db,i,now)
    active=db.allowed[t]
    top=mon.rank[i]<=10
    sets=dict(all=np.ones(len(t),bool),top=top,high=now,exact=v==CHART,
       up=now&(before>=0)&~prior,once=now&(d>20),again=now&(d==1),new5=now&(d>5),
       mid=(v>=80)&~now,missing=v<0,off=now&~active,on=now&active,topHigh=top&now,
       reset=prior&(v<0),drop=prior&(v>=0)&(v+10<=before),after=prior,
       lower=prior&(v>=0)&~now,baseOff=~active&~now,beforeDown=now&(db.x[i,20]<0)&(db.x[i,21]<0))
    return SimpleNamespace(db=db,mon=mon,i=i,t=t,k=k,v=v,before=before,lag=d,sets=sets,
       spans={p:period(db,w) for p,w in DATES.items()})


def old_net(a,n):
    """Exact formula used by score_audit.horizon. Any invalid outcome is excluded here only."""
    db=a.db
    i=a.i
    today=db.tape[db.lut[a.t,a.k]]
    nxt=db.tape[db.lut[np.minimum(a.t+1,db.days-1),a.k]]
    valid=(a.t+n<db.days)&(nxt[:,O]>0)&(nxt[:,O]<=1.28*today[:,C])
    before=today
    for j in range(1,n+1):
        day=np.minimum(a.t+j,db.days-1)
        after=db.tape[db.lut[day,a.k]]
        valid&=(today[:,SEG]==after[:,SEG])
        if j==n:valid&=~((after[:,H]==after[:,L])&(after[:,C]<.72*before[:,C]))
        before=after
    cost=(1.-.0005)*(1.-FEE-db.tax[day])/((1.+.0005)*(1.+FEE))
    return np.where(valid,100*(after[:,C]/np.maximum(nxt[:,O],1.e-10)*cost-1),np.nan)


def replay(a):
    y={n:old_net(a,n) for n in (1,5)}
    for p in ('main','2026'):
        start,last=a.spans[p]
        for k in ('all','top','high','up','exact','reset','drop','once','topHigh','on','off'):
            keep=a.sets[k]&(a.t>=start)&(a.t<last)
            sample=dict(signals=keep.sum())
            for n,v in y.items():
                s=keep&(a.t+n<=last)&np.isfinite(v)
                cell=dict(n=s.sum(),dates=len(np.unique(a.t[s])))
                if s.sum()>=10:
                    cell.update(mean=v[s].mean(),win=100*(v[s]>0).mean(),
                         median=np.median(v[s]),bad5=100*(v[s]<=-5).mean())
                sample['t'+str(n)]=cell
            emit('rsPriorPoint',period=p,group=k,**sample)
