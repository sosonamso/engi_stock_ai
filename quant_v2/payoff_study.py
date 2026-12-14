"""Owner-only research. Aggregate statistics only. No external writes or trading."""
import json
import sys
import traceback
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from entry_study import Study, BASE, span
from risk_model import fit_utility, EXITS
from breadth_study import emit

YEARS=range(2023,2027)


def panel():
    dates,ptr,meta=json.loads(Path('days.json').read_text())
    data=np.load('rows.npy',mmap_mode='r')
    x=np.load('z.npy',mmap_mode='r')
    market=np.load('market.npy')
    utility=fit_utility(data,x,market)
    bars=np.load('bars.npy',mmap_mode='r')
    n,m=bars.shape[:2]
    orders=np.full((n,10),-1,dtype=np.int32)
    atr=np.zeros((n,m))
    reg=np.zeros((n,2))
    scores=np.zeros((n,10))
    feat=np.zeros((n,10,50))
    index={day:i for i,day in enumerate(dates)}
    for j,(day,*_) in enumerate(meta):
        if day<'20190101':
            continue
        t=index[day]
        sl=slice(ptr[j],ptr[j+1])
        rows=data[sl]
        sid=rows[:,0].astype(int)
        assert sid.min()>=0 and np.isfinite(utility[sl]).all() and len(sid)>=10
        k=np.lexsort((-x[sl,44],-utility[sl]))[:10]
        orders[t]=sid[k]
        atr[t,sid]=rows[:,7]
        reg[t]=market[j,:2]
        scores[t]=utility[sl][k]
        feat[t]=x[sl][k]
    assert dates[-1]=='20261211' and np.isfinite(feat).all()
    return Study(bars,dates,orders,atr,(reg[:,0]>=.5).astype(float)), scores, feat, reg


def pay(closed,mask=None):
    t,k=np.where(closed[:,:,1]>0 if mask is None else (closed[:,:,1]>0)&mask)
    if not len(t):
        return [0,0,0]+[None]*4+[0,0]+[None]*5
    r,reason,age=closed[t,k].T
    dates,count=np.unique(t,return_counts=True)
    dr=np.add.reduceat(r,np.cumsum(count)-count)/count
    w=r[r>0];l=r[r<0]
    return [len(t),len(dates),len(w),r.mean(),np.median(r),w.mean() if w.size else None,
            l.mean() if l.size else None,(reason==2).sum(),(reason==1).sum(),age.mean(),
            dr.mean(),r.min(),w.sum()/-l.sum() if l.size else None, np.quantile(r,.1)]


def report(closed,years,scores):
    for name,ok in [('full',years>=2019),('past',years<2023),('recent',years>=2023),
                    ('pre26',years<=2025)]+[(str(y),years==y) for y in range(2019,2027)]:
        emit('pay/'+name,pay(closed,ok[:,None]))
    t,k=np.where(closed[:,:,1]>0)
    ret,why,age=closed[t,k].T
    emit('exit',[pay(closed,closed[:,:,1]==j) for j in [2,1,3,4,6]])
    emit('age', [age[ret>0].mean(),age[ret<0].mean(),(ret<0).sum(),
                 (ret==0).sum(),(ret[why==1]<-.08).sum(),(ret[why==1]>0).sum()])
    x=scores[t,k]
    limits=np.quantile(x,np.arange(1,10)/10)
    emit('cuts',limits)
    emit('rho',[spearmanr(x,ret).statistic])
    groups=np.searchsorted(limits,scores,side='right')
    for name,d in [('grade',groups),('rank',np.broadcast_to(np.arange(10),scores.shape))]:
        for j in range(10):
            emit(name+'/'+str(j+1),[pay(closed,(d==j)&y[:,None]) for y in
                 [years>=2019,years<2023,years>=2023]])


def contrast(closed,years,features):
    # All 50 factors are ranks in the closing cross-section, in percentile points.
    # Resample 20-session blocks, with all trades from a signal date kept together.
    t,k=np.where(np.isin(closed[:,:,1],[1.,2.]))
    winner=closed[t,k,1]==2
    x=(features[t,k]+1)*50
    periods=[np.ones(len(t),bool),years[t]<2023,years[t]>=2023]
    delta=[]
    for ok in periods:
        w=x[ok&winner];l=x[ok&~winner]
        delta.extend([w.mean(0),l.mean(0),w.mean(0)-l.mean(0)])
    emit('counts',[[np.sum(ok & winner),np.sum(ok & ~winner),len(np.unique(t[ok]))]
                   for ok in periods])
    blocks=(t-np.flatnonzero(years==2019)[0])//20
    nb=int(blocks.max()+1)
    def sums(ok):
        r=np.zeros((nb,51))
        np.add.at(r,blocks[ok],np.column_stack([x[ok],np.ones(ok.sum())]))
        return r
    rng=np.random.default_rng(20261211)
    weights=rng.multinomial(nb,np.full(nb,1/nb),size=4000)
    def avg(ok):
        sample=weights@sums(ok)
        assert sample[:,-1].min()>0
        return sample[:,:50]/sample[:,50:]
    boot=avg(winner)-avg(~winner)
    se=boot.std(0,ddof=1)
    scale=np.quantile(np.max(np.abs((boot-delta[2])/np.maximum(se,1e-10)),axis=1),.95)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    # Within-date differences for mixed dates only; each date has equal weight.
    pairs=[x[(t==d)&winner].mean(0)-x[(t==d)&~winner].mean(0)
           for d in np.intersect1d(t[winner],t[~winner])]
    paired=np.mean(pairs,axis=0) if pairs else np.zeros(50)
    emit('blocks',[nb,len(pairs),scale])
    for i,line in enumerate(np.array(delta+[lo,hi,delta[2]-scale*se,delta[2]+scale*se,paired]).T):
        emit('feature/'+str(i+1),line)


def results(info):
    return [info[k] for k in ('cagr','dd','final','trades','win','avg','exposure','life')]


def run_filter(study,mask,window='walk',slip=.0005):
    # Keep original slots and ranks; -1 skips an offer and has no effect on open lots.
    original=study.orders
    study.orders=np.ascontiguousarray(np.where(mask,original,-1),dtype=np.int32)
    try:
        if slip==.0005:study.check(window)
        return study.run(BASE,window,slip=slip)
    finally:
        study.orders=original


def walk(study,closed,years,scores,z,reg):
    # One model and a fixed 20% exclusion rule. No use of the target vs. stop screen.
    t,k=np.where(closed[:,:,1]>0)
    end=t+closed[t,k,2].astype(int)
    y=(closed[t,k,1]==1).astype(int)
    atr=study.ref.atr[np.arange(len(years))[:,None],study.orders.clip(min=0)]
    aux=np.broadcast_to(reg[:,None,:],(*scores.shape,2))
    x=np.concatenate([z,aux,atr[:,:,None],scores[:,:,None]],axis=2)
    scoregrade=np.full_like(scores,-1,dtype=int)
    risk=np.full_like(scores,np.nan)
    veto=np.zeros_like(scores,dtype=bool)
    prev=np.zeros_like(scores)
    for yr in YEARS:
        pivot=np.flatnonzero(years==yr)[0]
        train=(t+20<pivot)&(end<pivot)&(closed[t,k,1]!=6)
        test=years==yr
        a,b=t[train],k[train]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.02,solver='lbfgs',max_iter=1000))
        model.fit(x[a,b],y[train])
        prob=model.predict_proba(x[test].reshape(-1,x.shape[-1]))[:,1].reshape(-1,10)
        # Threshold from the historical eligible top-10 pool, not from the test year.
        past=((study.cap>0)&(np.arange(len(years))+20<pivot))
        old=model.predict_proba(x[past].reshape(-1,x.shape[-1]))[:,1]
        threshold=np.quantile(old,.8)
        limits=np.quantile(scores[a,b],np.arange(1,10)/10)
        scoregrade[test]=np.searchsorted(limits,scores[test],side='right')
        veto[test]=prob>=threshold
        risk[test]=prob
        prev[test]=y[train].mean()
        emit('cal/'+str(yr),[train.sum(),y[train].mean(),threshold,*limits])
    forward=(years>=2023)[:,None]
    eligible=forward&(study.cap>0)[:,None]
    base,_,fresh=run_filter(study,eligible)
    assert fresh[~(years>=2023),:,1].sum()==0
    for j in range(10):
        emit('forward/'+str(j+1),pay(fresh,(scoregrade==j)&forward))
    a,b=np.where((fresh[:,:,1]>0)&(fresh[:,:,1]!=6))
    y=(fresh[a,b,1]==1).astype(int)
    prob=risk[a,b]; intercept=prev[a,b]
    assert np.isfinite(prob).all()
    for tag,keep in [('all',years[a]>=2023)]+[(str(yr),years[a]==yr) for yr in YEARS]:
        u=y[keep];q=prob[keep];v=intercept[keep];reject=veto[a[keep],b[keep]]
        emit('accuracy/'+tag,[len(u),u.sum(),np.mean(q),roc_auc_score(u,q) if len(np.unique(u))>1 else None,
              np.mean((q-u)**2),np.mean((v-u)**2),reject.sum(),u[reject].sum(),
              q[reject].mean() if reject.any() else None])
    emit('removed',pay(fresh,veto))
    emit('held',pay(fresh,~veto))
    metric=spearmanr(scores[a,b],fresh[a,b,0]).statistic
    emit('walkrho',[metric])
    rules={'B':eligible,'noRisk':eligible&~veto,'upper50':eligible&(scoregrade>=5),
           'upper20':eligible&(scoregrade>=8),'noBottom':eligible&(scoregrade>=2)}
    first,last,_=study.windows['walk']
    for tag,mask in rules.items():
        result,nav,trades=run_filter(study,mask)
        emit('account/'+tag,results(result)+[0 if tag=='B' else int(np.broadcast_to(eligible,mask.shape).sum()-mask.sum())])
        emit('earned/'+tag,pay(trades))
        emit('cost/'+tag,results(run_filter(study,mask,slip=.0015)[0]))
        annual=[]
        for yr in YEARS:
            loc=np.where(years[first:last+1]==yr)[0]
            v=np.r_[nav[loc[0]-1] if loc[0] else 1e8,nav[loc]]
            annual.append([yr,v[-1]/v[0]-1,(v/np.maximum.accumulate(v)-1).min(),v[-1]/1e8])
        emit('annual/'+tag,annual)
        if tag in ('B','noRisk'):
            ends=[i-first for i in range(first,last+1)
                  if i==last or study.dates[i][:6]!=study.dates[i+1][:6]]
            emit('month/'+tag,nav[ends]/1e8)
    # Shuffle excluded ranks within each signal day, preserving counts per day.
    gen=np.random.default_rng(2397)
    randomized=[]
    for _ in range(300):
        keep=eligible & ~gen.permuted(veto,axis=1)
        order=np.ascontiguousarray(np.where(keep,study.orders,-1),dtype=np.int32)
        out=study.ref.run(order,(study.cap,0.),'atr2c',15,'walk')
        randomized.append([out['cagr'],out['dd'],out['avg'],out['win']])
    dist=np.array(randomized)
    emit('shuffle',np.quantile(dist,[.025,.5,.975],axis=0))
    emit('percentile',[(dist[:,0]<=run_filter(study,rules['noRisk'])[0]['cagr']).mean()])


def replay(study,stop,tp):
    """Independent payoff ledger. Cross-check its full path using the C++ simulator."""
    bars=study.ref.bars
    i,j,power=study.windows['full']
    fee=.00015;slip=.0005
    cash=nav=1e8
    path=[]
    lots=[]
    completed=np.zeros((*study.orders.shape,3))
    for t in range(i,j+1):
        slots=10-len(lots)
        if t>i and study.cap[t-1] and slots and cash>0:
            pool=min(cash,max(0.,nav-(nav-cash)))
            budget=min(nav/10,pool/slots)
            for k,s in enumerate(study.orders[t-1]):
                if len(lots)==10:break
                if s<0 or any(v[0]==s for v in lots):continue
                seg,op,cl,hi,lo,nom=bars[t,s]
                if not (seg==bars[t-1,s,0] and nom>0 and op>0 and op<=1.28*bars[t-1,s,2]):continue
                unit=nom*(1+slip)*(1+fee)
                qty=int(min(cash,budget)/unit)
                if qty<1:continue
                risk=stop/100 if stop else min(.12,max(.04,2*study.ref.atr[t-1,s]))
                cash-=qty*unit
                lots.append([s,seg,t-1,k,op,qty*nom,qty*unit,risk,1.,False,False])
        mtm=0.;hold=[]
        for s,seg,u,k,p,principal,cost,w,mark,frozen,pending in lots:
            b=bars[t,s]
            age=t-u
            frozen=frozen or b[0]!=seg
            why=0
            if frozen:
                if age>=20 or t==j:
                    why=4;proceeds=principal*mark*.7*(1-study.ref.tax[t]-fee-slip)
            else:
                o,c,h,l=b[1:5]/p
                goal=1+tp/100
                if not(h==l and h<.72*mark and t!=j):
                    if pending:why=1;px=o
                    elif o>=goal-1e-10:why=2;px=o
                    elif h>=goal-1e-10:why=2;px=goal
                    elif age>=20 or t==j:why=3 if age>=20 else 6;px=c
                    elif c<=1-w+1e-10:pending=True
                    if why:proceeds=principal*px*(1-slip)*(1-fee-study.ref.tax[t])
                elif c<=1-w+1e-10:pending=True
                mark=c
            if why:
                cash+=proceeds
                completed[u,k]=proceeds/cost-1,why,age
            else:
                mtm+=principal*mark
                hold.append([s,seg,u,k,p,principal,cost,w,mark,frozen,pending])
        lots=hold;nav=cash+mtm;path.append(nav)
    return np.array(path),completed


def exits(study,base):
    for stop in [0,6,8,10]:
        rule='atr2c' if not stop else 'paper'+str(stop)
        if stop:EXITS[rule]=(stop/100,0,1,0)
        for target in ([10,12,15,18,20,25,10000] if stop in (0,8) else [15,20]):
            out,path=study.ref.run(study.orders,(study.cap,0.),rule,target,'full',curve=True)
            trace,closed=replay(study,stop,target)
            np.testing.assert_allclose(trace,path,rtol=1e-9,atol=1e-4)
            if stop==0 and target==15:np.testing.assert_allclose(closed,base,atol=1e-8)
            label='rule/%s/%s'%(stop,target)
            stopped=closed[closed[:,:,1]==1,0]
            emit(label,[results(out),pay(closed),stopped.mean() if len(stopped) else None,
                        (stopped<-.08).sum(),out['width'],out['loss']])
            parts=[]
            for tag in ['select','walk','check','ytd']:
                obj=study.ref.run(study.orders,(study.cap,0.),rule,target,tag)
                parts.append(results(obj))
            emit('part/%s/%s'%(stop,target),parts)


def analyze(study,scores,features,reg,real=True):
    study.windows['walk']=span(study.dates,'20230101','20261211')
    study.ref.periods.update(study.windows)
    years=np.array([int(d[:4]) for d in study.dates])
    study.check('full')
    data,_,closed=study.run(BASE,'full')
    if real:
        np.testing.assert_allclose([data[k] for k in ['trades','win','dd','final','targets','stops']],
            [929,460/929,-.191608038,489430961.0849048,220,270],rtol=1e-7)
    emit('original',results(data))
    report(closed,years,scores)
    contrast(closed,years,features)
    walk(study,closed,years,scores,features,reg)
    exits(study,closed)
    print('PAYOFF_COMPLETE',flush=True)


def tests():
    c=np.zeros((4,2,3))
    c[0]=[[.10,2,3],[-.03,1,12]]
    c[2,1]=[-.02,3,20]
    np.testing.assert_allclose(pay(c)[:11],[3,2,1,.05/3,-.02,.1,-.025,1,1,35/3,.0075])
    assert pay(c,c[:,:,1]==6)[0]==0
    d=np.arange('2018-12-01','2026-12-12',dtype='datetime64[D]')
    dates=[str(v).replace('-','') for v in d[np.is_busday(d)]]
    n=len(dates)
    bars=np.tile([1,100,100,102,98,100],(n,10,1)).astype(float)
    ranks=np.full((n,10),-1,dtype=np.int32)
    atr=np.full((n,10),.04)
    s=dates.index('20200210')
    ranks[s,:3]=[0,1,2]
    bars[s+1,0,3]=116
    bars[s+1,1,2:5]=[91,101,90]
    bars[s+2,1,1:5]=[88,89,95,85]
    study=Study(bars,dates,ranks,atr,np.ones(n))
    path,closed=replay(study,8,15)
    assert closed[s,1,0]<-.12 and closed[s,0,1]==2 and closed[s,2,2]==20
    np.testing.assert_allclose(path,study.run(BASE,'full')[1],rtol=1e-9)
    allowed=np.ones_like(ranks,dtype=bool)
    allowed[s,1]=False
    assert run_filter(study,allowed,'full')[0]['trades']==2
    assert study.run(BASE,'full')[0]['trades']==3


if __name__=='__main__':
    try:
        tests()
        if sys.argv[1:]!=['--test']:
            analyze(*panel())
    except Exception as exc:
        print('PAYOFF_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
