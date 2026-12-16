"""One-criterion perturbations, industry transfer and post-selection checks."""
import numpy as np

from ..data import C, VOL
from ..evaluate import emit
from ..pullback.outcomes import play
from ..pullback.report import STRESS
from .forms import variants
from .industry import tags, peers
from .replica import calendar, event_masks
from .signals import leadership, inverse, percentiles, stack
from .statistics import event_summary, samples, observed, family_bounds


def trimmed_industry(g,ret,breadth):
    """Leave the company itself out of the median and capped-mean comparisons."""
    value = np.full((len(g),4),np.nan)
    for group in np.unique(g[g>=0]):
        take = np.flatnonzero(g==group)
        n = len(take)
        if n<5:
            continue
        matrix = np.broadcast_to(ret[take],(n,n))[~np.eye(n,dtype=bool)].reshape(n,n-1)
        value[take,0] = np.median(matrix,axis=1)
        value[take,1] = (matrix.sum(1)-matrix.max(1))/(n-2)
        value[take,2] = n-1
        value[take,3] = (breadth[take].sum()-breadth[take])/(n-1)
    good = np.isfinite(value[:,0])
    if good.any():
        for i in [0,1]:
            value[good,i] = percentiles(value[good,i])
    return value


def similar(c,ret,above,width=10):
    """Closest stocks in earlier demeaned returns. No overlap with measured move."""
    n = len(c)
    if n<=width or np.any(c<=0):
        return np.full((n,2),np.nan)
    a = np.diff(np.log(c),axis=1)
    a -= a.mean(0)
    a -= a.mean(1,keepdims=True)
    a /= np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-10)
    sim = a@a.T
    np.fill_diagonal(sim,-np.inf)
    idx = np.argpartition(-sim,width-1,axis=1)[:,:width]
    assert not (idx==np.arange(n)[:,None]).any()
    return np.column_stack([percentiles(ret[idx].mean(1)),above[idx].mean(1)])


def context(db,pat,sector,normalized,eligible):
    e = pat.e
    r = np.zeros((len(e),13))+np.nan
    active = np.flatnonzero(eligible&(db.year[e.t]>=2012))
    for day in np.unique(e.t[active]):
        ids = np.flatnonzero(e.t==day)
        sl=db.sl(day)
        x,grp = db.x[sl],sector[sl]
        b = x[:,20]>0
        pivot = x[:,2]
        v = peers(grp,pivot,b)
        norm=peers(normalized[sl],pivot,b)
        older=peers(grp,x[:,3],b)
        limited=trimmed_industry(grp,pivot,b)
        keys=db.sid[sl]
        q = db.tape[db.lut[day-140:day-19,keys],C].T
        assert q.shape==(len(keys),121)
        neighbors = similar(q,pivot,b)
        at = np.arange(day-21,day+1)
        c = db.tape[db.lut[at[:,None],keys],C].T
        lag=peers(grp,c[:,-2]/c[:,0]-1,c[:,-2]>c[:,-21:-1].mean(1))
        includes = np.column_stack([v,norm,older[:,0],limited,neighbors,lag])
        r[ids] = includes[e.ix[ids]-sl.start]
    return r


def settings(db,tr,rev,pat,sector,normalized,flags):
    e = pat.e
    groups = event_masks(db,tr,rev,pat,flags)
    start=rev[e.origin,e.sid]
    assert (start>=0).all()
    loose=tr.valid[start]&stack(db.tape[db.lut[e.origin,e.sid],C],tr.ma50[start],
        tr.ma150[start],tr.ma200[start],tr.slope[start],db.x[start,24],db.x[start,25],
        tr.score[start]+.10)
    x = context(db,pat,sector,normalized,loose)
    p,breadth,norm,nb,long,median,capped,n,_,proxy,spread,lag,lb = x.T
    q=pat.masks['quiet']
    base=(p>=.70)&(breadth>=.50)
    assert np.array_equal(q&base,groups['core'])
    alt = dict(core=groups['core'],norm=q&(norm>=.70)&(nb>=.50),
               extraPeers=q&base&(n>=9),morePeers=q&base&(n>=14),
               median=q&(median>=.70)&(breadth>=.50),dropTop=q&(capped>=.70)&(breadth>=.50),
               lag=q&(lag>=.70)&(lb>=.50),slow=q&(long>=.70)&(breadth>=.50),
               rank65=q&(p>=.65)&(breadth>=.50),rank75=q&(p>=.75)&(breadth>=.50),
               breadth40=q&(p>=.7)&(breadth>=.40),breadth60=q&(p>=.7)&(breadth>=.60),
               proxy=q&(proxy>=.7)&(spread>=.50),proxyNo=q&(proxy<.7)&(spread>=.50),
               agree=q&base&(proxy>=.7)&(spread>=.50))
    ratio=db.tape[db.lut[e.t[:,None]+np.arange(-1,1),e.sid[:,None]],VOL].mean(1)/tr.vol[start]
    demand=db.x[start,40]
    for v,tag in [(.7,'dry70'),(.9,'dry90')]:
        alt[tag]=base&pat.masks['power']&(ratio<=v)
    for v,tag in [(1.3,'burst13'),(1.7,'burst17')]:
        alt[tag]=base&pat.masks['trend']&(demand>=v)&(ratio<=.80)
    alt['rs60']=base&loose&(demand>=1.5)&(ratio<=.8)
    alt['rs80']=groups['core']&(tr.score[start]>=.80)
    return alt


def controlled_null(db,e,out,selection,known,span,reps=6000):
    a,b=span
    inside,valid=observed(e,out,span)
    keep=inside&valid.fill&known
    y=100*out.net[keep]
    hit=100*out.hit[keep].astype(float)
    flag=selection[keep]
    if flag.sum()<10:
        return {'n':flag.sum()}
    t=e.t[keep]
    quarter=np.array([int(db.dates[i][:4])*4+(int(db.dates[i][4:6])-1)//3 for i in t])
    vals=np.zeros((reps,2))
    rng=np.random.default_rng(994321+a)
    movable=0
    for q in np.unique(quarter):
        ids=np.flatnonzero(quarter==q)
        m=flag[ids].sum()
        if m==0:
            continue
        if m<len(ids):
            movable+=m
        # Uniform subset without replacement on every repetition.
        idx=ids[np.argpartition(rng.random((reps,len(ids))),m-1,axis=1)[:,:m]]
        vals+=np.column_stack([y[idx].sum(1),hit[idx].sum(1)])
    vals/=flag.sum()
    obs=np.array([y[flag].mean(),hit[flag].mean()])
    return dict(n=flag.sum(),movable=movable,pool=len(y),obs=obs,
                bounds=np.percentile(vals,[2.5,50,97.5],axis=0),reps=reps,
                asGood=(vals>=obs-1.e-10).sum(0))


def broad(db,all_setups,flags,span,period):
    """Report family bands on original membership, flow and combined comparisons."""
    bank={}
    for name,pat in all_setups.items():
        e=pat.e
        out=play(db,e)
        for base in ('all','focus'):
            select=pat.masks['all' if base=='all' else 'launch' if name=='cross' else 'quiet']
            for source in ('peers','flow','both'):
                if period!='screenTest' and source!='peers':
                    continue
                good,status=flags[source]
                for level,on in [('yes',status),('no',~status)]:
                    mask=select&good[e.ix]&on[e.ix]
                    bank['_'.join([name,base,source,level])]=samples(e,out,mask,span)[:,3:]
    for block in (20,60):
        family_bounds(period,bank,span,block)


def study(db):
    tr=leadership(db)
    rev=inverse(db)
    sector,flags=tags(db)
    meta=np.memmap(db.root/'coverage',dtype='i4',mode='r').reshape(-1,5)
    assert len(meta)==db.n and np.array_equal(meta[:,1]>0,sector>=0)
    setups=variants(db,tr)
    pat=setups['retest']
    e=pat.e
    out=play(db,e)
    hard=play(db,e,STRESS['hard'])
    alt=settings(db,tr,rev,pat,sector,meta[:,3],flags)
    exact=alt['core']
    known=pat.masks['quiet']&flags['peers'][0][e.ix]
    live=np.asarray(db.dates)[db.t]>='20180301'
    for year in range(2018,2027):
        selected=(db.year[db.t]==year)&live
        covered=flags['peers'][0]
        keep=pat.masks['quiet']&(db.year[e.t]==year)&(e.t>=calendar(db)['full'][0])
        emit('ldIdentity',year=year,n=selected.sum(),codes=meta[selected,0].sum(),
             exact=meta[selected,1].sum(),normal=meta[selected,2].sum(),
             placeholders=meta[selected,4].sum(),available=(selected&covered).sum(),
             quiet=keep.sum(),linked=(keep&covered[e.ix]).sum(),core=(keep&exact).sum())
    windows=calendar(db)
    windows['older']=db.span(2012,2017)
    windows['sameYears']=db.span(2012,2026)
    for period,span in windows.items():
        if period=='bridge':
            continue
        for name,sel in alt.items():
            if period in ('older','sameYears') and name not in ('proxy','proxyNo'):
                continue
            z=event_summary(e,out,sel,span)
            trial=event_summary(e,hard,sel,span,ci=False)
            inside,obs=observed(e,out,span)
            n=(inside&obs.fill&sel&exact).sum()
            emit('ldStability',period=period,mode=name,overlap=n,stress=trial.get('ev'),**z)
        if period in ('test','pre','pool','full','vintage'):
            emit('ldPlace',period=period,**controlled_null(db,e,out,exact,known,span))
    for period,key in [('screenTest','test'),('screenPool','pool'),('screenFull','full')]:
        broad(db,setups,flags,windows[key],period)
