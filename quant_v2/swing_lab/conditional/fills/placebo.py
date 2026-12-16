"""Is delayed entry useful beyond rationing the existing B queue?"""
from dataclasses import replace
import numpy as np
from ...shortlist import prepare
from ...evaluate import emit
from ..statistics import period
from .execution import plan,rise,source,recovery_arms,candles
from .replay import comparable
from . import fast


def masks(random,kind,hit,continues):
    """All decisions are post-reservation. Same-count permutations and
    continuation loss use ex-post labels for diagnostics only."""
    if len(hit)%10 or len(continues)!=len(hit):raise ValueError('queue')
    if kind=='days':return np.repeat(random.random(len(hit)//10)<.5,10)
    if kind=='withinDay':
        x=hit.reshape(-1,10)
        return random.permuted(x,axis=1).ravel()
    if kind.startswith('blind'):return random.random(len(hit))<int(kind[5:])/100.
    if kind.startswith('thin'):return random.random(len(hit))>=int(kind[4:])/100.
    if kind.startswith('fast'):
        v=float(kind[4:])/100.
        # More likely to lose the moves that finish over the order limit.
        # Counts match the independent erasure in expectation in this span.
        share=(continues&hit).sum()/max(1,hit.sum())
        hi=min(1.,v/max(1.e-9,share))
        lo=max(0.,(v-share*hi)/max(1.e-9,1.-share))
        return random.random(len(hit))>=np.where(continues,hi,lo)
    raise ValueError('mask')


def summary(paths,target):
    names=['cagr','total','dd','n','b','r','win','exposure','offered']
    x=np.array([[v[k] for k in names] for v in paths])
    higher=x[:,0]>=target['cagr']
    lowerRisk=x[:,2]>=target['dd']
    return dict(draws=len(x),beat=higher.sum(),risk=lowerRisk.sum(),both=(higher&lowerRisk).sum(),
                **{k:np.percentile(v,[5,50,95]) for k,v in zip(names,x.T)})


def driver(db,top,arm,tag):
    a=plan(db,top,tag)
    b=comparable(a,np.ones(len(a.ix),bool))
    sources=[b['B'],b['touch']]
    days=a.base.t
    px=candles(db,a.base)
    begin,last=period(db,'all')
    periods=['all','test',('20260101','20261214')]
    if tag=='regular':periods.extend(('old','prior'))
    for end in sorted({period(db,p)[1] for p in periods}):
        grid=[fast.prepare(db,s,arm,end,begin) for s in sources]
        for p in periods:
            span=period(db,p)
            if span[1]!=end:continue
            inside=(days>=span[0])&(days<span[-1])
            hit=b['touch'].y.start.fill&inside
            high=(px.cl>a.base.cap)&hit
            duration=fast.years(db,span)
            def run(leg,mask=None):
                r=fast.play(grid[leg],span[0],mask)
                r.pop('nav')
                r['cagr']=100*((1+r['total']/100)**(1/duration)-1.)
                return r
            for k,s in enumerate(sources):
                error=max(fast.verify(db,s,arm,span,grid[k],v) for v in
                          (None,np.random.default_rng(72027).random(len(days))<.53))
                emit('rsReconcile',mode=('B','live')[k],group=tag,period=p,error=error,**run(k))
            kinds=['blind50','withinDay','days','thin10','fast10']
            if tag=='regular':kinds+=['blind25','blind75','thin5','fast1','fast2.5','fast5']
            for kind in kinds:
                step=1 if kind.startswith(('thin','fast')) else 0
                count=1000 if kind=='blind50' and tag=='regular' else 400
                # The thin and fast scenarios use exactly the same random
                # uniform variates. These are model sensitivities.
                rng=np.random.default_rng(422671+span[0])
                sims=[]
                for _ in range(count):
                    mask=masks(rng,kind,hit,high)
                    sims.append(run(step,mask))
                emit('rsShuffle',mode=kind,group=tag,period=p,
                     baseline=run(0)['cagr'],candidate=run(1)['cagr'],
                     eligible=hit.sum(),above=high.sum(),**summary(sims,run(1)))
            print('PLACEBO_PERIOD_READY',tag,p,flush=True)


def study(db):
    top=prepare(db)
    for tag,arm in recovery_arms(db).items():
        driver(db,top,replace(arm,daily=2),tag)
