"""Causal predictors for the continuation value of a position already held."""
from dataclasses import dataclass
import numpy as np
from ...data import O,C,H,L,VOL,SEG,HOLD
from ...evaluate import emit
from ...shortlist import normalize,model,blend
from ...network import SEEDS,expected
from ...diagnostics import auc,spearman
from ...rebuild.validation import circular_sum

AGE=3
SEQUENCE=20
NETS=('mlp','cnn','lstm','gru')


@dataclass
class Sample:
    indices:np.ndarray
    offers:np.ndarray
    origin:np.ndarray
    decision:np.ndarray
    ready:np.ndarray
    y:np.ndarray
    x:dict
    path:np.ndarray


def features(db,mon,i,t,h,entry):
    # Only a surviving trajectory up to the review close is allowed.
    assert entry in ('B','touch')
    days=t[:,None]+np.arange(-SEQUENCE,1)
    assert days.min()>=0 and (days[:,-1]==t).all()
    bars=db.tape[db.lut[days,db.sid[i,None]]]
    assert (bars[:,:,SEG]==bars[:,:1,SEG]).all() and (bars[:,0,SEG]>0).all()
    w=bars[:,1:]
    prev=bars[:,:-1,C]
    close,hi,lo,vol=(w[:,:,k] for k in (C,H,L,VOL))
    where=(2*close-hi-lo)/np.maximum(hi-lo,.000001*close)
    seq=np.stack([np.log(w[:,:,k]/prev) for k in (O,H,L,C)]
                 +[np.log(vol/vol.mean(1,keepdims=True)),where],axis=2)
    seq=np.concatenate([seq,db.breadth[days[:,1:]]],axis=2)
    last=db.t[i]
    assert np.array_equal(last+AGE,t)
    now=np.array([mon.row(db,d,s) for d,s in zip(t,db.sid[i])])
    ok=now>=0
    n=np.maximum(now,0)
    c=bars[:,:,C]
    up=np.stack([c[:,-j]/c[:,-j-1]-1 for j in (1,2,3)],axis=1)
    b=bars[:,-AGE:]
    # Entry-day intraday extremes can precede a touch fill.
    # Use only the closes for excursions from paid price.
    progress=np.column_stack([[getattr(e,k) for e in h] for k in ('price','paid','pct','move')])
    ratio=progress[:,1]
    traj=b[:,:,C]/c[:,-1,None]*ratio[:,None]
    latest=b[:,-1,:]
    loc=(2*latest[:,C]-latest[:,L]-latest[:,H])/np.maximum(latest[:,H]-latest[:,L],1.e-9)
    avg=bars[:,:-AGE,VOL].mean(1)
    first=c[:,-1]/c[:,-1-AGE]-1
    value=db.x[i,32]
    price=np.column_stack([ratio-1,progress[:,2],value,db.stops[i],first,up,(ratio-1)/np.maximum(value,.001),
             traj.max(1)-1,traj.min(1)-1,ratio/traj.max(1)-1,
             c[:,-1]/c[:,-5:].mean(1)-1,c[:,-1]/c[:,-20:].mean(1)-1,
             np.log(b[:,:,VOL]/avg[:,None]),loc,latest[:,C]/latest[:,O]-1,
             latest[:,H]/latest[:,L]-1,ratio<1,progress[:,2]<.02])
    market=np.column_stack([price,db.breadth[last],db.breadth[t],db.breadth[t]-db.breadth[t-1],
                    db.breadth[t]-db.breadth[t-5],db.breadth[t]<.50])
    position=np.column_stack([market,mon.rank[i]/10.,db.base[i],ok,
                   np.where(ok,mon.rank[n]/np.maximum(1,np.diff(db.ptr)[t]),.5),
                   np.where(ok,db.base[n],0.),np.where(ok,np.log1p(mon.rank[n]),0.)])
    full=np.column_stack([position,db.z[i],np.where(ok[:,None],db.z[n],0.)])
    calibrated=np.array([[e.points<0,e.prior<0,e.points-50 if e.points>=0 else 0,
                    e.prior-50 if e.prior>=0 else 0,e.diff or 0,e.negative,e.alert]
                     for e in h],float)
    design=dict(price=price,market=market,position=position,full=full,scored=np.column_stack([position,calibrated]))
    assert all(np.isfinite(v).all() for v in design.values()) and np.isfinite(seq).all()
    return design,seq


def make(paths,entry):
    db=paths.db
    triples=[(r,e) for r in paths.traces.values() for e in r.days if e.age==AGE]
    i=np.array([r.i for r,e in triples])
    j=np.array([r.j for r,e in triples])
    origin=db.t[i]
    t=origin+AGE
    hold=[e for r,e in triples]
    x,bars=features(db,paths.mon,i,t,hold,entry)
    y=np.full(len(t),np.nan)
    ready=np.full(len(t),db.days,dtype=int)
    for z,(r,e) in enumerate(triples):
        if r.origin+HOLD>=db.days:continue
        a,b=paths.effect(r.i,e,db.days-1)
        ready[z]=max(a.end,r.origin+HOLD)
        y[z]=a.pnl-b.pnl
    assert np.all(ready>t)
    return Sample(i,j,origin,t,ready,y,x,bars)


def split(sample,first,last,from_day=0):
    # Unknown future labels never remove an inference case.
    train=np.flatnonzero((sample.origin>=from_day)&(sample.ready<first)&np.isfinite(sample.y))
    test=np.flatnonzero((sample.decision>=first)&(sample.decision<=last))
    if len(train)<25 or not len(test):raise ValueError('empty year')
    assert sample.ready[train].max()<first<=sample.decision[test].min()
    return train,test


def ridge(x,y,q,penalty=.20):
    # One fixed penalty relative to per-column variance after scaling.
    center=y.mean()
    lhs=x.T@x+penalty*len(y)*np.eye(x.shape[1])
    return center+q@np.linalg.solve(lhs,x.T@(y-center))


def train(db,s,entry,epochs=8):
    forecasts={}
    odds={}
    tails={}
    def put(k,pred,part,container=forecasts):
        assert np.isfinite(pred).all() and pred.shape==part.shape
        v=container.setdefault(k,np.full(len(s.y),np.nan))
        assert not np.isfinite(v[part]).any()
        v[part]=pred
    for year in range(2022,2027):
        first,last=db.span(year,year)
        tr,te=split(s,first,last)
        y=s.y[tr]
        task=dict(entry=entry,year=year)
        audit=dict(n=len(tr),dates=len(set(s.decision[tr])),target=len(te),
                mature=db.dates[s.ready[tr].max()],first=db.dates[s.decision[te].min()],
                latestInput=db.dates[s.decision[tr].max()])
        put('constant',np.full(len(te),y.mean()),te)
        put('constant',np.full(len(te),(y>0).mean()),te,odds)
        put('constant',np.full(len(te),(y<=-.08).mean()),te,tails)
        for k in ('price','market','position','full'):
            x,q=normalize(s.x[k][tr],s.x[k][te])
            put(k,ridge(x,y,q),te)
        if year>=2024:
            take,right=split(s,first,last,db.span(2022,2022)[0])
            np.testing.assert_array_equal(right,te)
            audit.update(scored=len(take),lastScore=db.dates[s.ready[take].max()])
            for k,j in [('position','unscored'),('scored','scored')]:
                x,q=normalize(s.x[k][take],s.x[k][te])
                put(j,ridge(x,s.y[take],q),te)
        a,b=normalize(s.x['full'][tr],s.x['full'][te])
        hist,after=normalize(s.path[tr],s.path[te])
        emit('rsHoldFold',**task,**audit,channels=s.path.shape[-1],length=SEQUENCE,
               dimensions={k:v.shape[1] for k,v in s.x.items()})
        sets=[]
        for name in NETS:
            bars=None if name=='mlp' else hist
            query=None if name=='mlp' else after
            predictions=[]
            losses=[]
            for seed in SEEDS:
                net=model(name,seed,a.shape[1],s.path.shape[1:])
                history=net.fit(a,y,bars,epochs=epochs,batch=384,lr=.002)
                losses.append(history)
                predictions.append(net.predict(b,query))
            merged=blend(predictions)
            sets.append(merged)
            put(name,expected(merged)[0],te)
            put(name,merged[:,0],te,odds)
            put(name,merged[:,3],te,tails)
            emit('rsHoldFit',**task,mode=name,params=sum(x.size for x in net.params),
                 loss=np.mean(losses,axis=0),seeds=len(SEEDS),epochs=epochs)
        combined=blend(sets)
        put('blend',expected(combined)[0],te)
        put('blend',combined[:,0],te,odds)
        put('blend',combined[:,3],te,tails)
        np.testing.assert_allclose(forecasts['blend'][te],np.mean([forecasts[k][te] for k in NETS],axis=0),atol=1.e-10)
    return forecasts,odds,tails


def report(s,predictions,span,ids,meta):
    value,up,bad=predictions
    start,last=span
    base=((s.origin>=start)&(s.ready<=last)&np.isfinite(s.y))
    if ids is not None:base&=np.isin(s.indices,list(ids))
    for k,v in value.items():
        if k in ('scored','unscored') and meta['period'] not in ('recent','y26'):continue
        take=base&np.isfinite(v)
        assert np.array_equal(take,base)
        y=s.y[take]
        vote=v[take]
        t=s.decision[take]
        exit0=vote<0
        n=len(y);events=int(exit0.sum())
        item=dict(n=n,days=len(set(t)),sale=events)
        if n<10:continue
        yard=value['constant'][take]
        a=(vote-y)**2
        b=(yard-y)**2
        item.update(predicted=100*vote.mean(),held=100*y.mean(),absolute=100*np.abs(vote-y).mean(),
               success=100*np.mean(y>0),accuracy=100*np.mean((vote>0)==(y>0)),
               correlation=spearman(y,vote),rmse=100*np.sqrt(a.mean()),
               gain=100*(b-a).mean()/b.mean(),ev=-100*(exit0*y).mean())
        if events>=10:item['saleDelta']=-100*y[exit0].mean()
        if n-events>=10:item['kept']=100*y[~exit0].mean()
        if k in up:
            p=up[k][take];risk=bad[k][take]
            item.update(auc=auc(y,p),brier=((p-(y>0))**2).mean(),riskAuc=auc(-y>=.08,risk),
                        forecastWin=100*p.mean(),predRisk=100*risk.mean(),actualRisk=100*np.mean(y<=-.08))
        if k in ('position','blend','full') and events>=10 and len(set(t))>=10:
            info=np.zeros((last-start+1,3))
            np.add.at(info,t-start,np.column_stack((np.ones(n),-100*exit0*y,b-a)))
            draw=circular_sum(info,60,4000,11602)
            ok=draw[:,0]>0
            if ok.mean()>.95:
                item.update(interval=np.percentile(draw[ok,1]/draw[ok,0],[2.5,97.5]),
                            better=100*np.mean(draw[ok,2]>0))
        emit('rsHoldForecast',mode=k,**meta,**item)


def signals(paths,s,prediction):
    value,odds,_=prediction
    rule={k:(v<0) for k,v in value.items() if k!='constant'}
    rule.update(margin=value['blend']<-.005,coin=odds['blend']<.50,
                all3=np.isfinite(value['blend']),unanimous=np.all([value[k]<0 for k in NETS],axis=0))
    lookup={r.i:r.j for r in paths.traces.values() if any(e.age==AGE for e in r.days)}
    hit=np.array([lookup.get(i,-1) for i in s.indices])
    assert len(set(hit[hit>=0]))==np.sum(hit>=0)
    for k,flag in rule.items():
        array=np.zeros((len(paths.s.ids),HOLD),bool)
        array[hit[flag&(hit>=0)],AGE-1]=True
        # 'market' is the name of a rule in holdreview. Prefix all model keys.
        paths.add('ai_'+k,array)
    return int((hit>=0).sum()),len(lookup)
