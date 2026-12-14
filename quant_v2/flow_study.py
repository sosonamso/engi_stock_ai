"""B rank replacement and reuse of partial-sale capacity. Publish aggregates only."""
import ctypes as ct
import sys, traceback
from pathlib import Path
import json
import numpy as np
from risk_model import fit_utility, allocation
from trail_study import Study as Reference, RULES, PERIODS, choose, emit, HASH

# Extra limit, maximum size and minimum ticket apply only beyond name 10.
CONTROLS={'B':('F15',20),'E':('halvest12',20),'F':('15p25t15',60),'G':('15p25t12',20)}
BASE=(0,0,1,0,0,0)
RANK={f'R{n}-{r}-{c}':(n,r,c,0,0,0) for n in (3,5,10) for r in (30,100,300,500) for c in (1,2)}
CASH={f'{x}{m}-{size}-{lo}':(0,0,1,m,size,lo)
      for x in 'EFG' for m in (1,2,5,10) for size in (5,10) for lo in (0,3)}
GROUPS={'R':list(RANK),**{x:[k for k in CASH if k[0]==x] for x in 'EFG'}}
CONFIG={**{k:BASE for k in CONTROLS},**RANK,**CASH}
BASIC='cagr ret dd trades life exposure turnover drag'.split()
MORE=('win avg early stop hit trail sales buy sell fees active maxnames extra exbuy expnl exmean '
      'exwin exsmall rotations filled meanrot rotbetter rotworse rotdiff saved partial unknown').split()
COLS=BASIC+MORE

def model():
    dates,ptr,meta=json.loads(Path('days.json').read_text())
    rows=np.load('rows.npy',mmap_mode='r')
    x=np.load('z.npy',mmap_mode='r')
    market=np.load('market.npy')
    scores=fit_utility(rows,x,market)
    bars=np.load('bars.npy',mmap_mode='r')
    n,m=bars.shape[:2]
    orders=np.full((n,10),-1,dtype=np.int32)
    atr=np.zeros((n,m))
    ranks=np.zeros((n,m),dtype=np.int32)
    br=np.zeros(n)
    index={d:i for i,d in enumerate(dates)}
    for j,(day,*_) in enumerate(meta):
        if day<'20190101':continue
        t=index[day];sl=slice(ptr[j],ptr[j+1]);z=rows[sl]
        sid=z[:,0].astype(int)
        if len(sid)<10 or not np.isfinite(scores[sl]).all() or min(sid)<0 or not np.all(z[:,7]>0):
            raise ValueError('model')
        seq=sid[np.lexsort((-x[sl,44],-scores[sl]))]
        orders[t]=seq[:10]
        ranks[t,seq]=np.arange(1,len(seq)+1)
        atr[t,sid]=z[:,7]
        br[t]=market[j,0]
    if dates[-1]!='20261211' or np.any(orders[index[min(d for d in dates if d>='20190101')]:]<0):
        raise ValueError('date range')
    return bars,dates,orders,atr,allocation('wide',br,br,br)[0],ranks

def owner(k):return 'B' if k[0]=='R' else k[-1] if k[0]=='J' else k[0]
def specs(chosen):
    return {**CONFIG,**{'J'+g:RANK[chosen['R'][0]][:3]+CASH[chosen[g][0]][3:] for g in 'EFG'}}
def pack(a,cols):return [a[name] for name in cols]
def avg(arr):return float(arr.mean()) if arr.size else 0.

class Study:
    def __init__(self,bars,dates,orders,atr,cap,ranks):
        self.ref=Reference(bars,dates,orders,atr,cap)
        self.ranks=ranks
        self.cfg=CONFIG.copy()
        if ranks.shape!=bars.shape[:2] or not np.all((cap==0)|(cap==1)):raise ValueError('shape')
        self.fn=ct.CDLL(str(Path(__file__).resolve().with_name('flow_account.so'))).flow_account
        I=ct.c_int;D=ct.c_double
        A=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
        ids=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
        self.fn.argtypes=[I,I,A,A,ids,A,A,ids,I,I,I,D,D,D,I,I,I,I,I,D,D,I,D,D,A,A,A]
        self.fn.restype=I

    def run(self,k,p='eval',slip=.0005,cut=.30,audit=False,limited=False):
        s=self.ref
        i,j,power=s.windows[p]
        n=j-i+1
        curve=np.zeros(n);flows=np.zeros((n,16));trace=np.zeros((n*10,15))
        key,h=CONTROLS[owner(k)]
        age,rank,confirm,extra,amount,low=self.cfg[k]
        count=self.fn(*s.bars.shape[:2],s.bars,s.ref.tax,s.orders,s.ref.atr,s.cap,self.ranks,
                      i,j,*RULES[key],h,age,rank,confirm,extra,amount/100,low/100,int(limited),slip,cut,
                      curve,flows,trace)
        if count<0 or count>len(trace) or not np.isfinite(curve).all():raise ValueError('flow account '+str(count))
        tr=trace[:count]
        buy,bc,extra_buy,extra_n,usage,names,free,sales,sell,broken,sc,swap,partial,cash,signal,weak=flows.T
        close=tr[:,4].astype(int)-i
        opening=tr[:,0].astype(int)-i
        reason=tr[:,5]
        added=tr[tr[:,11]==1];replaced=tr[reason==7]
        old=np.r_[1e8,cash[:-1]]
        # Reconcile gross amounts, net proceeds and cash independently day by day.
        if not (np.allclose(old-buy-bc,free,atol=.0001,rtol=1e-9)
                and np.allclose(free+sell+broken-sc,cash,atol=.0001,rtol=1e-9)
                and np.allclose(np.bincount(opening,weights=tr[:,13],minlength=n),buy+bc,atol=.001)
                and abs((tr[:,14]-tr[:,13]).sum()-(curve[-1]-1e8))<.01
                and np.allclose(names,np.cumsum(np.bincount(opening,minlength=n))-np.r_[0,np.cumsum(np.bincount(close,minlength=n))[:-1]])
                and np.all(usage<=1+1e-9) and free.min()>=-.01 and sales.sum()==len(tr)+tr[:,10].sum()
                and len(added)==extra_n.sum() and names.max()<=10+extra and len(replaced)==swap.sum()):
            raise ValueError('ledger consistency')
        if limited:
            # Reconstruct restricted cash using only order totals and prior receipts.
            credit=0.
            for d in range(n):
                new=tr[(opening==d)&(tr[:,11]==1),13].sum() if extra_n[d] else 0.
                credit=min(credit,free[d]+new)-new
                if credit<-.0001:raise ValueError('unfunded extra entry')
                credit=max(0.,credit)+partial[d]
        better=worse=filled=0;benefit=[];saved=[]
        if audit:
            buys={}
            for t,sid in tr[:,:2].astype(int):buys.setdefault(t,set()).add(sid)
            for row in tr:
                t,sid=int(row[0]),int(row[1]);last=int(row[4])
                if sid not in s.orders[t-1] or not s.cap[t-1]:raise ValueError('entry')
                net,leave,stage=s.standalone(row,key,j,h)
                if row[5]!=7:
                    if abs(net-row[6])>1e-8 or leave!=last or stage!=row[9]:raise ValueError('exit replay')
                else:
                    # Keep the original entry and quantity; disable that forced sale only.
                    if last-t<age or row[9] or last>leave:raise ValueError('replacement')
                    filled+=bool(buys.get(last+1,set())-{sid})
                    benefit.append(row[6]-net);saved.append(leave-last)
                    better+=row[6]>net+1e-8;worse+=row[6]<net-1e-8
        years=1/power;mean_nav=curve.mean()
        fees=bc.sum()+sc.sum()
        dd=(curve/np.maximum.accumulate(np.r_[1e8,curve])[1:]-1).min()
        ans=dict(cagr=(curve[-1]/1e8)**power-1,ret=curve[-1]/1e8-1,dd=dd,trades=count,
                 life=avg(close-opening+1),exposure=usage.mean(),turnover=min(buy.sum(),sell.sum())/mean_nav/years,
                 drag=fees/mean_nav/years,win=avg(tr[:,6]>0),avg=avg(tr[:,6]),
                 early=((reason==1)&(close-opening<5)).sum(),stop=(reason==1).sum(),hit=(tr[:,7]>=0).sum(),
                 trail=(reason==5).sum(),sales=sales.sum(),buy=buy.sum(),sell=sell.sum(),fees=fees,
                 active=names.mean(),maxnames=names.max(),extra=len(added),exbuy=extra_buy.sum(),
                 expnl=(added[:,14]-added[:,13]).sum(),exmean=avg(added[:,6]),exwin=avg(added[:,6]>0),
                 exsmall=(added[:,13]<np.r_[1e8,curve[:-1]][added[:,0].astype(int)-i]*.03).sum(),
                 rotations=len(replaced),filled=filled,meanrot=avg(replaced[:,6]),rotbetter=better,rotworse=worse,
                 rotdiff=avg(np.array(benefit)),saved=avg(np.array(saved)),partial=partial.sum(),unknown=(reason==4).sum())
        return ans,curve,tr,flows

    def replay(self):
        for p in PERIODS:
            self.ref.check(p)
            for k,(rule,days) in CONTROLS.items():
                expect,nav,tr=self.ref.run(rule,p,days)
                a,series,trace,_=self.run(k,p)
                np.testing.assert_allclose(series,nav,atol=.0001,rtol=1e-10)
                np.testing.assert_allclose(trace[:,:11],tr,atol=1e-8,rtol=1e-10)
        print('FLOW_REPLAY_OK',flush=True)

def summarize(s):
    s.replay()
    total=0
    for p in ['select','eval','full','check','ytd']:
        results={}
        def evaluate(k):
            nonlocal total
            a,curve,_,_=s.run(k,p,audit=p in ('eval','full'))
            results[k]=a
            emit('a '+p+' '+k,pack(a,COLS if p in ('eval','full') else BASIC))
            if p in ('eval','full'):
                total+=a['trades']
                stress=[]
                for opt in [dict(slip=.0015),dict(cut=1.)]:
                    z=s.run(k,p,**opt)[0]
                    stress.extend((z['cagr'],z['dd']))
                emit('stress '+p+' '+k,stress)
            if p=='eval':
                i,j,_=s.ref.windows[p]
                ix=[t-i for t in range(i,j+1) if t==j or s.ref.dates[t][:6]!=s.ref.dates[t+1][:6]]
                emit('month '+k,(curve[ix]/1e8).tolist())
        for k in list(s.cfg):evaluate(k)
        if p=='select':
            locked={g:choose(results,keys) for g,keys in GROUPS.items()}
            emit('chosen',locked)
            s.cfg=specs(locked)
            for k in ('JE','JF','JG'):evaluate(k)
    for year in range(2019,2027):
        emit('year '+str(year),[s.run(k,str(year))[0]['ret'] for k in s.cfg])
    emit('audit',total)
    print('FLOW_AUDIT_OK',total,flush=True)
    print('RS_COMPLETE',HASH.hexdigest(),flush=True)

if __name__=='__main__':
    try:summarize(Study(*model()))
    except Exception as exc:
        print('FLOW_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
