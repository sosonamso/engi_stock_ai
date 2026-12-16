"""Dependence, calibration and a forensic test of the right-hand edge."""
import numpy as np
from ...evaluate import emit
from .score_tape import BENCHMARK,CHART,events,old_net
from .score_model import mature
from .score_targets import masks

def fresh(a):
    """The old history grows only when 20 labels are available.
    Reproduce it for diagnosis. Only the session clock is used downstream.
    """
    from score_audit import Freshness
    top=a.sets['high']
    stop=a.db.days-20
    lag=a.lag
    prior=a.t-lag
    old=top&(np.minimum(stop,a.t)-np.minimum(stop,prior)>20)
    true=top&(lag>20)
    assert np.array_equal(true,a.sets['once'])
    # Evaluate the corrected legacy counter on every decision.
    independent=Freshness()
    boundaries=np.flatnonzero(np.r_[True,a.t[1:]!=a.t[:-1],True])
    for left,right in zip(boundaries[:-1],boundaries[1:]):
        independent.advance()
        for j in left+np.flatnonzero(top[left:right]):
            assert independent.first(a.k[j])==true[j]
    assert not (old&~true).any()
    one=old_net(a,1)
    five=old_net(a,5)
    for p in ('main','2026'):
        start,end=a.spans[p]
        within=(a.t>=start)&(a.t<end)
        for mode,take in [('calendar',true),('training',old)]:
            allowed=within&take
            info=dict(n=allowed.sum(),changes=((old!=true)&within).sum(),
                before=((old!=true)&within&(a.t<stop)).sum())
            for h,v in ((1,one),(5,five)):
                sample=v[allowed&np.isfinite(v)&(a.t+h<=end)]
                info['n'+str(h)]=len(sample)
                if len(sample)>=10:info['mean'+str(h)]=sample.mean()
            emit('rsFreshClock',mode=mode,period=p,**info)


def effective(n):
    n=np.asarray(n,dtype=float)
    if len(n)==0 or n.sum()<=0:return 0.
    return n.sum()**2/(n@n)


def remove(y,t):
    u=np.unique(t,return_inverse=True)[1]
    count=np.bincount(u)
    weight=np.bincount(u,weights=y)
    rest=len(y)-count
    result=dict(n=len(count),effective=effective(count),maxPct=100*max(count)/len(y),
                equal=(weight/count).mean(),positive=100*(weight>0).mean())
    ok=rest>=10
    if ok.any():
        rem=(y.sum()-weight[ok])/rest[ok]
        result.update(worst=rem.min(),best=rem.max())
    return result


def training(z,w):
    db=z.db
    for yr,(model,edge,display) in w.ref.items():
        valid=mature(z,yr,20)&np.isfinite(z.legacy)
        c=z.states*11+np.searchsorted(edge,z.raw)
        for group,flag in [('high',display>=BENCHMARK),('exact',display==CHART),
                           ('extreme',display==100)]:
            use=valid&flag[c]
            test=(z.year==yr)&flag[c]
            count=use.sum()
            stamp=dict(year=yr,group=group,train=count,cells=flag.sum(),test=test.sum(),
                active=(test&db.allowed[z.t]).sum(),dates=len(np.unique(z.t[test])))
            if count>=10:
                y=z.legacy[use]
                days=z.t[use]
                label=z.year[use]
                no=label!=2020
                stamp.update(average=y.mean(),win=100*(y>0).mean(),median=np.median(y),below=100*(y<=-8).mean(),
                    day=remove(y,days),month=remove(y,(days-days[0])//20),yearDrop=remove(y,label),
                    over20=(label==2020).sum(),without20=y[no].mean() if no.sum()>=10 else None)
                if test.sum():
                    stamp.update(predicted=model.models['cell'][c[test],0].mean(),
                        predWin=100*model.models['cell'][c[test],1].mean())
            emit('rsReference',**stamp)
            if yr==2026 and group in ('high','exact'):
                for trainYear in range(2019,2026):
                    k=use&(z.year==trainYear)
                    y=z.legacy[k]
                    v=dict(n=k.sum(),dates=len(np.unique(z.t[k])))
                    if k.sum()>=10:v.update(mean=y.mean(),win=100*(y>0).mean(),weight=100*len(y)/count)
                    emit('rsSourceYear',year=trainYear,group=group,**v)
        # A failure to score may be due to too few names, too few sessions or both.
        if yr==2026:
            for s in range(6):
                j=slice(11*s,11*(s+1))
                n=model.n[j]
                days=model.days[j]
                emit('rsStateReason',state=s,valid=n.sum(),mostDays=days.max(),fewestDays=days.min(),
                    unscored=(display[j]<0).sum(),onlyN=((n<100)&(days>=40)).sum(),
                    onlyDays=((n>=100)&(days<40)).sum(),both=((n<100)&(days<40)).sum())


def realized(z,w):
    db=z.db
    labels=masks(z)
    pred=w.models[20]['display']
    first=w.ids[0]
    for p,(start,end) in dict(main=db.span(2022,2026),recent=db.span(2024,2026),
                 **{str(y):db.span(y,y) for y in range(2022,2027)}).items():
        visible=(z.t>=start)&(z.t+20<=end)
        for k in ('all','base','low','med','upper','high','exact','other'):
            live=visible&labels[k]
            known=live&np.isfinite(z.legacy)
            ix=np.flatnonzero(known)
            values=z.legacy[ix]
            d=dict(eligible=live.sum(),n=len(ix),dates=len(np.unique(z.t[ix])))
            if len(ix)>=10:
                expected,wp,pbad=pred[ix-first].T
                paid=z.returns[20][ix]
                days=z.t[ix]
                d.update(expect=expected.mean(),predWin=100*wp.mean(),predRisk=100*pbad.mean(),
                   mean=values.mean(),win=100*(values>0).mean(),risk=100*(values<=-8).mean(),
                   median=np.median(values),bias=expected.mean()-values.mean(),samePaid=paid.mean(),
                   paid=z.returns[20][live].mean(),filled=z.filled[20][live].sum(),
                   day=remove(values,days),block=remove(values,(days-days[0])//20))
            emit('rsActualPoint',period=p,group=k,**d)


def exclusion(z,a):
    db=z.db
    days=np.asarray(db.dates)
    top=a.sets['high']
    names=dict(high=top,exact=a.sets['exact'],other=top&~a.sets['exact'],
       reset=a.sets['reset'],drop=a.sets['drop'],first=a.sets['once'],repeat=a.sets['again'])
    assert np.array_equal(z.i[-len(a.i):],a.i)
    window=(days>='20261123')&(days<='20261130')
    for h in (1,5,20):
        y=z.returns[h][-len(a.i):]
        intervenes=np.convolve(window.astype(int),np.ones(h+1),mode='full')[h:h+db.days]>0
        span=intervenes[a.t]
        keep=np.isfinite(y)
        start=(days[a.t]=='20261125')
        entry=(days[a.t]=='20261126')
        late=(days[a.t]=='20261127')
        for p,w in [('main',np.ones(len(y),bool)),('2026',db.year[a.t]==2026)]:
            for key,s in names.items():
                use=s&keep&w
                for mode,mask in [('all',keep),('before',days[np.minimum(db.days-1,a.t+h)]<'20261123'),
                    ('known',span),('outside',~span),('first',start),('second',entry),('third',late)]:
                    # Level and exceptional influence only; no change to the selection rule.
                    u=mask&use
                    info=dict(n=u.sum(),days=len(np.unique(a.t[u])))
                    if u.sum()>=10:
                        v=y[u]
                        info.update(mean=v.mean(),win=100*(v>0).mean(),loss=100*(v<=-8).mean(),
                           jump=100*(v>=8).mean(),median=np.median(v),eff=remove(v,a.t[u]))
                    emit('rsKnownWeek',horizon=h,period=p,mode=mode,group=key,**info)


def check(z,w,mon):
    a=events(z.db,mon)
    fresh(a)
    training(z,w)
    realized(z,w)
    exclusion(z,a)
