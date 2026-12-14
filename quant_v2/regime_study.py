"""Regime switches and foreign-flow weights. Only portfolio aggregates leave this process."""
from collections import defaultdict
import ctypes as ct
from itertools import product
from pathlib import Path
import sys
import traceback
import numpy as np

import investor_study as inv
import rank_ic as ic
import risk_model

emit=inv.emit
FIELDS='cagr ret dd trades win avg life exposure early stop target unknown'.split()
RANGE=range(5,51)
COARSE=range(5,51,5)
NPLACEBO=250
Q1='60BNX'


def classify(breadth,high):
    # Long breadth only. Compare integer percentages to avoid floating boundary errors.
    return np.where(breadth>=high/100,0,np.where(breadth<=(100-high)/100,2,1))


def mix_score(base,foreign,pct):
    if not 0<=pct<=50:raise ValueError('weight')
    w=pct/100.
    return (1.-w)*base+w*foreign


def switch(orders,cap,state,rule):
    """Use the regime at signal close; change new orders only, never force existing sales."""
    if len(rule)!=3 or rule[0] not in 'BN' or rule[1] not in 'BN' or rule[2] not in 'BNX':
        raise ValueError('rule')
    series=np.array(list(rule))[state]
    book=np.where((series=='N')[:,None],orders['N'],orders['B'])
    return np.ascontiguousarray(book,dtype='int32'),np.where(series=='X',0.,cap)


def choose(keys,values):
    return max(keys,key=lambda k:values[k]['cagr'])


def splice(configs,years,choices):
    a,b=(v.copy() for v in configs['B'])
    for yr,key in choices.items():
        mask=years==yr
        a[mask]=configs[key][0][mask]
        b[mask]=configs[key][1][mask]
    return a,b


def stat(x):
    return [x[f] for f in FIELDS]


def deal_log(ledger,orders,cap):
    """Replay identical entry prices in the audited trade-level simulator."""
    fn=ct.CDLL(str(Path(__file__).with_name('entry_account.so').resolve())).entry_account
    A=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    idx=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
    I=ct.c_int;F=ct.c_double
    fn.argtypes=[I,I,A,A,idx,A,A,A,I,I,I,F,F,I,A,A,A]
    fn.restype=I
    i,j,_=ledger.periods['all']
    t=np.arange(len(orders))[:,None]
    lev=np.ascontiguousarray(ledger.bars[np.minimum(t+1,len(t)-1),np.maximum(0,orders),1])
    curve=np.zeros(j-i+1);out=np.zeros(18);closed=np.zeros((*orders.shape,3))
    rc=fn(ledger.n,ledger.m,ledger.bars,ledger.tax,orders,ledger.atr,cap,lev,
          i,j,1,.0005,.30,0,out,curve,closed)
    if rc:raise ValueError('deal replay')
    result,path=ledger.run(orders,(cap,0.),'atr2c',15,'all',curve=True)
    np.testing.assert_allclose(path,curve,rtol=1e-10)
    rows={(t,orders[t,p]):closed[t,p] for t,p in zip(*np.where(closed[:,:,1]>0))}
    if len(rows)!=result['trades']:raise ValueError('deal count')
    return rows


def describe(a):
    if not a:return [0,None,None,0,0,0,0,None,None]
    r,why,age=np.array(a).T
    return [len(r),r.mean(),(r>0).mean(),(why==2).sum(),(why==1).sum(),
            ((why==1)&(age<=5)).sum(),(why==4).sum(),age.mean(),np.median(r)]


def attribution(ledger,config,state,tags):
    logs={k:deal_log(ledger,*config[k]) for k in tags}
    base=logs['B']
    for k,rows in logs.items():
        left=base.keys()-rows.keys()
        right=rows.keys()-base.keys()
        same=rows.keys()&base.keys()
        for key in same:
            np.testing.assert_allclose(rows[key],base[key],rtol=1e-10)
        emit('trades '+k,[len(same),describe([base[t] for t in left]),describe([rows[t] for t in right]),
             *[describe([v for (t,s),v in rows.items() if state[t]==flag]) for flag in range(3)]])


class Signals:
    def __init__(self,n,gate):
        self.data={}
        self.gate=gate
        self.orders={f'F{v}':np.full((n,10),-1,np.int32) for v in RANGE}
        self.back=np.full((n,10),-1,np.int32)
    def add(self,t,ids,r,z,ok,liq):
        self.data[t]=(ids.copy(),r.copy(),z.copy(),ok.copy(),liq.copy())
        for w in RANGE:
            ix=np.lexsort((-liq,-mix_score(r,z,w)))
            self.orders['F'+str(w)][t]=ids[ix[:10]]
        self.back[t]=ids[np.lexsort((-liq,-(.8*r-.2*z)))[:10]]


def explanation(signals,bars,book,state,end):
    # Conditional diagnostics use the same signal days and forward window.
    metrics=defaultdict(list)
    rng=np.random.default_rng(20261211)
    fake=np.full((NPLACEBO,len(bars),10),-1,np.int32)
    for t,(sid,r,z,ok,liq) in signals.data.items():
        if not signals.gate[t] or t>=end:continue
        ranked=np.lexsort((-liq,-r))
        base=ranked[:10]
        foreign=np.lexsort((-liq,-mix_score(r,z,20)))[:10]
        np.testing.assert_array_equal(sid[base],book['B'][t])
        np.testing.assert_array_equal(sid[foreign],book['F20'][t])
        # Permute observed foreign ranks within baseline deciles, leaving missing observations neutral.
        z0=np.tile(z,(NPLACEBO,1))
        for group in np.array_split(ranked,10):
            sel=group[ok[group]]
            perm=np.argsort(rng.random((NPLACEBO,len(sel))),axis=1)
            z0[:,sel]=z[sel][perm]
        scores=mix_score(r,z0,20)
        fake[:,t]=sid[np.lexsort((-np.broadcast_to(liq,scores.shape),-scores),axis=1)[:,:10]]
        plus=np.setdiff1d(foreign,base)
        minus=np.setdiff1d(base,foreign)
        metrics['overlap'].append([10-len(plus),np.mean(z[base]),np.mean(z[foreign])])
        for h in (5,10,20):
            if t+h>end:continue
            ret=inv.forward(bars,t,sid,h)
            unit=np.nan_to_num(ret,nan=0.)
            top50=ranked[:50]
            joint=ok & np.isfinite(ret)
            restricted=top50[joint[top50]]
            if len(restricted)<30:continue
            def corr(i):
                matrix=ic.units(np.column_stack([z[i],ret[i]]))
                return matrix[:,0]@matrix[:,1]
            high=restricted[np.argsort(-z[restricted],kind='stable')[:10]]
            low=restricted[np.argsort(z[restricted],kind='stable')[:10]]
            a,b=unit[base].mean(),unit[foreign].mean()
            row=[a,b,b-a,corr(joint),corr(restricted),unit[high].mean()-unit[low].mean(),
                 unit[plus].sum(),unit[minus].sum(),len(plus)]
            metrics[str(h)].append(row)
            metrics[f'{h}g{state[t]}'].append(row)
    for tag,obs in metrics.items():
        z=np.array(obs)
        if tag=='overlap':
            emit('overlap',[len(z),z.mean(0)])
        else:
            mean,_,tt,_=ic.hac(z,int(tag.split('g')[0]))
            emit('matched '+tag,[len(z),mean[:6],tt[2:6],z[:,6:8].sum(0)/max(z[:,8].sum(),1),int(z[:,8].sum())])
    return fake


def diagnostics(ledger,config,gate,long,i,j,lag):
    # Post-selection sensitivity checks. Winners were identified on this same history.
    if lag==2:
        for k in config:
            if k[0].isdigit():
                orders,cap=config[k]
                x=ledger.run(orders,(cap,0.),'atr2c',15,'all')
                emit('lag2 '+k,[x['cagr'],x['dd'],x['trades']])
        return
    flags=classify(long,65)
    for s in range(3):
        positions=np.flatnonzero((flags[i:j]==s)&(gate[i:j]>0))+i
        byyear=[sum(ledger.dates[t].startswith(str(y)) for t in positions) for y in (2024,2025,2026)]
        emit('breadth65 '+str(s),[int((flags[i:j+1]==s).sum()),len(positions),byyear])
    for k in ['B','N','F20','F21','65BNB']:
        orders,cap=config[k]
        parts=[]
        for rule,goal in [('atr2c',15),('none',15),('atr2c',float('inf')),('none',float('inf'))]:
            x=ledger.run(orders,(cap,0.),rule,goal,'all')
            if (rule=='none' and x['stop']) or (np.isinf(goal) and x['target']):
                raise ValueError('exit diagnostic')
            parts.append(stat(x))
        emit('exits '+k,parts)
        if k in ['B','N','65BNB']:
            rows=deal_log(ledger,orders,cap)
            emit('at65 '+k,[describe([v for (t,s),v in rows.items() if flags[t]==flag]) for flag in range(3)])
    # Keep other rules fixed, suppressing only weak-regime entries by signal year.
    orders,cap=config['65BNB']
    for y in ('2024','2025','2026','all'):
        weak=(flags==2) & np.array([y=='all' or d.startswith(y) for d in ledger.dates])
        x=ledger.run(orders,(np.where(weak,0.,cap),0.),'atr2c',15,'all')
        emit('pause65 '+y,stat(x))


def run(f,bars,flows,lag=1,*,check=True,extra_only=False):
    days=f['dates'].tolist()
    years=np.array([int(d[:4]) for d in days])
    sig=Signals(len(days),f['breadth'][:,0]>=.5)
    picks,atr,gate=inv.build(f,bars,flows,lag,observer=sig.add)
    if lag==1:
        np.testing.assert_array_equal(picks['X01'],sig.orders['F20'])
    ledger=risk_model.Ledger(bars,days,atr,atr)
    inv.periods(ledger)
    i,j,power=ledger.periods['all']
    t25=days.index(next(d for d in days if d.startswith('2025')))
    ledger.periods['live']=(t25,j,365.2425/((inv.dt.datetime.strptime(days[j],'%Y%m%d')-inv.dt.datetime.strptime(days[t25],'%Y%m%d')).days+1))
    months=[t-i for t in range(i,j+1) if t==j or days[t][:6]!=days[t+1][:6]]
    long=f['breadth'][:,1]
    state=classify(long,60)
    book=dict(B=picks['B'],N=picks['B20'],Neg=sig.back,**sig.orders)
    config={k:(order,gate) for k,order in book.items()}
    switches=[]
    for h in [60,55,65]:
        flags=classify(long,h)
        for rule in product('BN','BN','BNX'):
            s=''.join(rule)
            if s in ('BBB','NNN'):continue
            key=str(h)+s
            config[key]=switch(book,gate,flags,s)
            switches.append(key)
    def sim(key,period='all',**opts):
        mat,cap=config[key]
        return ledger.run(mat,(cap,0.),'atr2c',15,period,curve=True,**opts)
    def replay(key):
        return {p:sim(key,p)[0] for p in ['all','2024','2025','2026','early','live']}
    diagnostics(ledger,config,gate,long,i,j,lag)
    if extra_only:return
    grid=list(config)
    if lag==2:
        for k in ['B','N',Q1]+['F'+str(v) for v in RANGE]:
            x=sim(k)[0]
            emit('delay '+k,[x['cagr'],x['dd'],x['trades']])
        return
    emit('columns',FIELDS)
    emit('calendar',[days[m+i][:6] for m in months])
    emit('regimes',[[int((state[i:j+1]==q).sum()),int(gate[i:j][state[i:j]==q].sum())] for q in range(3)])
    stats={k:replay(k) for k in grid}
    if check:
        for k,expected,num in [('B',.282001893,327),('N',.311713611,325),('F20',.354049036,338)]:
            a=stats[k]['all']
            if abs(a['cagr']-expected)>1e-7 or a['trades']!=num:raise ValueError('anchor')
    families={'Switch':['B','N']+switches,'Weight':['B']+['F'+str(v) for v in RANGE],
              'Grid':['B']+['F'+str(v) for v in COARSE]}
    extra=[]
    for label,ks in families.items():
        selections=[choose(ks,{k:stats[k][p] for k in ks}) for p in ['2024','early','all']]
        out='Walk'+label
        config[out]=splice(config,years,{2025:selections[0],2026:selections[1]})
        stats[out]=replay(out)
        extra.append(out)
        emit('choice '+label,selections)
    tags=list(dict.fromkeys(['B','N',Q1,'60BNN','60BBX','60NNX','F20','Neg',
         choose(families['Weight'],{k:stats[k]['all'] for k in families['Weight']}),
         choose(families['Switch'],{k:stats[k]['all'] for k in families['Switch']})]))
    for k in grid+extra:
        z=stats[k]
        stress=[sim(k,**opts)[0] for opts in [dict(slip=.0015),dict(cut=1.),dict(lag=2)]]
        emit('perf '+k,[stat(z['all']),stat(z['early'])[:3],stat(z['live'])[:3],
                         *[stat(z[str(y)])[1:3] for y in (2024,2025,2026)],
                         *[[s['cagr'],s['dd']] for s in stress]])
        if k in tags or k in extra or k in [f'F{v}' for v in COARSE]:
            emit('curve '+k,sim(k)[1][months]/1e8)
    attribution(ledger,config,state,tags)
    placebo=explanation(sig,bars,book,state,j)
    results=np.array([ledger.run(m,(gate,0.),'atr2c',15,'all')['cagr'] for m in placebo])
    emit('random',[len(results),np.quantile(results,[.025,.5,.975]),int((results>=stats['F20']['all']['cagr']).sum())])


if __name__=='__main__':
    try:
        inputs=inv.inputs()
        extra_only=sys.argv[1:]==["--diagnostics"]
        run(*inputs,extra_only=extra_only)
        run(*inputs,lag=2,extra_only=extra_only)
        print('REGIME_COMPLETE',inv.D.hexdigest())
    except Exception as exc:
        print('REGIME_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
