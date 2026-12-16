"""Execution, cash, start date, and failure stress on the frozen four books."""
from dataclasses import replace
import numpy as np
from ..evaluate import emit
from ..account import Costs
from ..stages import low_atr
from ..shortlist import prepare
from ..rebuild.book import TESTS
from .bplace import flatix,stop
from .orders import Bid,execute
from .outcome import play
from .breadth import market,NORMAL
from .features import features
from .ledger import original,feed,simulate,compare
from .statistics import period


def metrics(r):
    v=r.metrics()
    return {k:v[k] for k in ('n','total','cagr','dd','avg','win','exposure','sharpe','worstday','tail','break')}


def point(x,years):
    levels=x.cumsum(axis=1)
    peak=np.maximum.accumulate(np.maximum(levels,0.),axis=1)
    dd=100*np.expm1((levels-peak).min(axis=1))
    rate=100*np.expm1(levels[:,-1]/years)
    return rate,dd


def sample(x,y,years,block,count=3000):
    """Paired NAV path bootstrap. Measures variability, not tomorrow's edge."""
    n=len(x)
    rng=np.random.default_rng(7381+block+n)
    buf=[]
    for a in range(0,count,100):
        r=min(count-a,100)
        samples=rng.integers(0,n,(r,(n+block-1)//block))
        ids=((samples[:,:,None]+np.arange(block))%n).reshape(r,-1)[:,:n]
        p,d=point(x[ids],years)
        q,e=point(y[ids],years)
        buf.append(np.column_stack([p,d,q,e,q-p,e-d]))
    z=np.vstack(buf)
    return dict(interval=np.percentile(z,[2.5,50,97.5],axis=0),rate=100*(z[:,4]>0).mean(),
                shallower=100*(z[:,5]>0).mean(),both=100*(z[:,4:].min(axis=1)>0).mean())


def sequence(db,core):
    for p in ('all','test','hist','prior','follow'):
        books={k:simulate(db,v,period(db,p)) for k,v in core.items()}
        for k,res in books.items():
            vec=np.log1p(res.series())
            h=res.nav
            dd=h/np.maximum.accumulate(h)-1
            worst=dd.argmin()
            peak=h[:worst+1].argmax()
            recovery=np.flatnonzero(h[worst:]>=h[peak])
            episodes=np.diff(np.r_[0,(dd<-1.e-10).astype(int),0])
            first=np.flatnonzero(episodes>0)
            last=np.flatnonzero(episodes<0)
            trade=np.array([z.pnl for z in res.trades])
            weights=np.array([(z.proceeds-z.cost)/h[z.day-res.t0] for z in res.trades])
            net=np.sort(weights)
            emit('rsPath',mode=k,period=p,underwater=(dd< -1.e-10).sum(),
                 longest=(last-first).max() if len(last) else 0,
                 back=int(recovery[0]) if len(recovery) else None,fall=worst-peak,
                 p05=np.percentile(trade,5)*100,severe=(trade<=-.10).sum(),
                 gross5=net[-5:].sum()*100,**metrics(res))
            if k=='B':continue
            for d in (20,60,120):
                est=sample(np.log1p(books['B'].series()),vec,res.length,d)
                emit('rsPathCI',period=p,mode=k,block=d,**est)
    for s in range(2016,2025):
        for k,sources in core.items():
            r=simulate(db,sources,db.span(s,s+2))
            emit('rsStart',mode=k,first=s,last=s+2,**metrics(r))


def missing(db,base,rsi):
    """Artificial independent cancels AFTER slot reservation. No rank refill."""
    y=base.y
    x=y.start
    rng=np.random.default_rng(776890)
    for p in ('all','test'):
        span=period(db,p)
        for pct in (10,30,50):
            out=[]
            for _ in range(50):
                date=np.where(rng.random(len(x.day))<pct/100,-1,x.day)
                policy=replace(base,y=replace(y,start=replace(x,day=date)))
                r=simulate(db,[policy,rsi],span)
                q=r.metrics()
                out.append([q[k] for k in ('n','cagr','dd','exposure')])
            emit('rsSkip',period=p,loss=pct,m=50,levels=np.percentile(out,[5,50,95],axis=0))


def study(db):
    rows=low_atr(db,prepare(db))
    f=features(db)
    v=market(db,f,f.rsi5)
    ix=np.flatnonzero(f.only&f.rsi5&~db.allowed[db.t]&v.upper[db.t])
    def recovery(slip=.001,cut=.30):
        y=play(db,execute(db,ix,Bid('open',slip=slip)),replace(NORMAL,slip=slip,haircut=cut))
        return feed(db,y,tag='rsi',sort=-f.value[ix])
    core={}
    k=flatix(rows)
    for tag,cut,slip,cross in [
        ('usual',.30,.001,.001),('noRecovery',1.,.001,.001),('midLoss',.50,.001,.001),
        ('higher',.30,.002,.001),('impact',.30,.003,.001),('hard',1.,.002,.002)]:
        term=replace(TESTS['strict'],costs=Costs(cut=cut,slip=slip,through=cross))
        base=original(db,rows,classic=term)
        raised=stop(db,k,Bid('plus1',slip=slip,cross=cross),term,tag='B')
        touch=stop(db,k,Bid('plus1',slip=slip,cross=cross,proof='touch'),term,tag='B')
        arm=recovery(slip,cut)
        pair={'B':[base],'one':[raised],'BPlus':[base,arm],'onePlus':[raised,arm],
              'touchPlus':[touch,arm],'restPlus':[stop(db,k,Bid('plus1',slip=slip,cross=cross,gap='rest'),term,tag='B'),arm]}
        compare(db,pair,('all','test','hist','follow'),'scenario',group=tag,control='B',ci=False)
        if tag=='usual':core={a:pair[a] for a in ('B','one','BPlus','onePlus')}
    base,arm=core['onePlus']
    sequence(db,core)
    missing(db,base,arm)
    for cap in (.1,.08,.05):
        cases={k:[replace(u,cap=cap) for u in r] for k,r in core.items()}
        for n in (1,2,3,5):
            cases['all'+str(n)]=[replace(u,cap=cap,daily=n) for u in core['onePlus']]
            cases['rsi'+str(n)]=[replace(base,cap=cap),replace(arm,cap=cap,daily=n)]
        compare(db,cases,('hist','all','test','follow'),'capacity',group=str(round(cap*100)),
                control='onePlus',ci=cap==.1)
