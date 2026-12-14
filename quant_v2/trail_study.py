"""Daily B with staged exits. Only aggregated statistics leave the runner."""
from pathlib import Path
import ctypes as ct
import sys
import traceback
import numpy as np
from risk_model import Ledger
from entry_study import training_input, PERIODS, span, choose
from risk_study import emit, HASH

BASE='F15'
WIDTHS=[5,8,10,12,15,-1]
RULES={'F15':(15,1.,0.,0.),'F30':(30,1.,0.,0.)}
PLANS={f'{a}p{b}':(a,b/100,0.) for a in (15,30) for b in (0,25,50,75)}
PLANS.update({'thirds':(15,1/3,1/3),'halves':(15,.5,.25)})
def code(plan,w):return plan+'t'+(str(w) if w>0 else 'A')
for plan,args in PLANS.items():
    for w in WIDTHS:RULES[code(plan,w)]=(*args,w/100 if w>0 else -1.)
KEYS=list(RULES)
PART=[k for k,(goal,q,_,_) in RULES.items() if 0<q<1]
GROUPS={'all':KEYS,'partial':PART,'first15':[k for k in PART if k.startswith('15p')],
        'first30':[k for k in PART if k.startswith('30p')],
        'two':[k for k in PART if k.startswith(('thirds','halves'))]}
METRICS='dd trades win avg life exposure stops early targets unknown forced loss top hit again partial trails negative sales small'.split()
COLS=['cagr','ret']+METRICS
SHORT='cagr ret dd trades win early hit partial trails'.split()
HORIZONS=(5,10,20,40,60)

class Study:
    def __init__(self,bars,dates,orders,atr,cap):
        n,m,_=bars.shape
        if len(dates)!=n or orders.shape!=(n,10) or cap.shape!=(n,):raise ValueError('shape')
        self.ref=Ledger(bars,dates,atr,atr)
        self.dates=dates;self.bars=bars;self.orders=orders;self.cap=cap
        self.windows={p:span(dates,a,b) for p,(a,b) in PERIODS.items()}
        self.windows.update({str(y):span(dates,str(y)+'0101',str(y)+'1231') for y in range(2019,2027)})
        self.ref.periods.update(self.windows)
        self.fn=ct.CDLL(str(Path(__file__).resolve().with_name('trail_account.so'))).trail_account
        I=ct.c_int;D=ct.c_double
        A=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
        ids=np.ctypeslib.ndpointer(dtype='int32',flags='C_CONTIGUOUS')
        self.fn.argtypes=[I,I,A,A,ids,A,A,I,I,I,D,D,D,I,I,I,D,D,A,A,A]
        self.fn.restype=I

    def run(self,k,p='eval',days=20,close=False,lag=1,slip=.0005,cut=.30):
        a,b,power=self.windows[p]
        out=np.zeros(1+len(METRICS));curve=np.zeros(b-a+1)
        trace=np.zeros(((b-a+1)*10,11))
        rc=self.fn(*self.bars.shape[:2],self.bars,self.ref.tax,self.orders,self.ref.atr,
                   self.cap,a,b,*RULES[k],days,int(close),lag,slip,cut,out,curve,trace)
        if rc or not np.isfinite(out).all():raise ValueError('account '+str(rc))
        d=dict(zip(METRICS,out[1:].tolist()))
        d.update(ret=out[0]/1e8-1,cagr=(out[0]/1e8)**power-1)
        tr=trace[:int(d['trades'])]
        if not (len(tr)+tr[:,10].sum()==d['sales'] and (tr[:,7]>=0).sum()==d['hit']
                and (tr[:,9]==2).sum()==d['again']):raise ValueError('trade count')
        return d,curve,tr

    def check(self,p):
        a,curve,tr=self.run(BASE,p)
        original,old=self.ref.run(self.orders,(self.cap,0.),'atr2c',15,p,curve=True)
        np.testing.assert_allclose(curve,old,rtol=1e-11,atol=1e-5)
        for name in 'ret dd cagr trades win avg life early unknown forced exposure loss'.split():
            np.testing.assert_allclose(a[name],original[name],rtol=1e-11,atol=1e-10)
        if a['targets']!=original['target'] or a['stops']!=original['stop']:raise ValueError('reason')
        return tr

    def after(self,tr,p):
        """Same-session price beyond the fill is excluded from every forward window."""
        exits=tr[tr[:,5]==2]
        last=self.windows[p][1]
        result={}
        for h in HORIZONS:
            rows=[];short=broken=0
            for u,s,_,_,t,_,_,_,fill,_,_ in exits:
                u,s,t=int(u),int(s),int(t)
                if last-t<h:short+=1;continue
                b=self.bars[t+1:t+1+h,s]
                if not np.all(b[:,0]==self.bars[t,s,0]):broken+=1;continue
                buy=self.bars[u,s,1]
                peak=b[:,3].max()/buy
                price=buy*fill
                # For peak-to-trough use high only AFTER the bar closes.
                prior=np.maximum.accumulate(np.r_[price,b[:-1,3]])
                rows.append([peak/fill-1,b[-1,2]/price-1,b[:,4].min()/price-1,
                             peak>=1.30-1e-10,peak>=1.50-1e-10,b[:,4].min()<=buy,
                             (b[:,4]/prior-1).min(),fill>=1.30-1e-10])
            z=np.array(rows)
            out=[len(exits),len(z),short,broken]
            if len(z):
                hi,cl,lo,h30,h50,back,give,g30=z.T
                out.extend([hi.mean(),np.median(hi),np.quantile(hi,.75),cl.mean(),np.median(cl),
                            (cl>0).sum(),(hi>=.10-1e-10).sum(),h30.sum(),h50.sum(),back.sum(),
                            np.median(lo),np.median(give),(lo<=-.10+1e-10).sum(),g30.sum()])
            result[str(h)]=out
        return result

    def standalone(self,row,k,last,days=20):
        """Independent, one-order replay. Cash flows are expressed per original share."""
        t,s,qty,width=row[:4];t,s=int(t),int(s)
        goal,q,z,d=RULES[k]
        gap=d if d>0 else width
        fee,slip=.00015,.0005
        paid=0.;left=qty;stage=0;pending=False;high=0;mark=1.;broken=False
        segment,basis=self.bars[t,s,:2]
        for j in range(t,last+1):
            b=self.bars[j,s];age=j-t+1
            broken=broken or b[0]!=segment
            f=(1-slip)*(1-fee-self.ref.tax[j])
            if broken:
                if age>=(days if stage else 20) or j==last:
                    paid+=left*mark*.7*(1-self.ref.tax[j]-fee-slip)
                    break
                continue
            o,c,h,l=b[1:5]/basis
            locked=h==l and h<.72*mark and j!=last
            mark=c
            if not locked:
                if pending:
                    paid+=left*o*f
                    break
                if not stage and h>=1+goal/100-1e-10:
                    n=int(qty*q+1e-10);paid+=n*max(o,1+goal/100)*f;left-=n;stage=1
                if stage==1 and z and h>=1.30-1e-10:
                    n=int(qty*z+1e-10);paid+=n*max(o,1.30)*f;left-=n;stage=2
                if not left:break
                if age>=(days if stage else 20) or j==last:
                    paid+=left*c*f
                    break
            if stage:high=max(high,h)
            pending=pending or c<=max(1-width,high*(1-gap))+1e-10
        return paid/(qty*(1+slip)*(1+fee))-1,j,stage

    def matched(self,tr,k,p):
        base=tr[tr[:,5]==2];last=self.windows[p][1]
        if not len(base):return [0]*11
        result=np.array([self.standalone(row,k,last) for row in base])
        new,t,stage=result.T
        delta=new-base[:,6]
        return [len(base),base[:,6].mean(),new.mean(),delta.mean(),np.median(delta),
                (delta>1e-8).sum(),(delta< -1e-8).sum(),(new<0).sum(),(t-base[:,4]).mean(),
                (stage>=1).sum(),(stage==2).sum()]

    def audit(self,tr,k,p):
        last=self.windows[p][1]
        for row in tr:
            net,j,stage=self.standalone(row,k,last)
            if abs(net-row[6])>1e-8 or j!=row[4] or stage!=row[9]:raise ValueError('independent replay')

def pack(a,cols):return [a[k] for k in cols]
def summarize(s):
    bases={p:s.check(p) for p in PERIODS}
    print('TRAIL_REPLAY_OK',flush=True)
    totals=0
    for p in ['select','eval','full','check','ytd']:
        results={}
        if p in ('eval','full','select'):emit('path '+p,s.after(bases[p],p))
        for k in KEYS:
            a,curve,tr=s.run(k,p)
            results[k]=a
            emit('a '+p+' '+k,pack(a,COLS if p in ('eval','full') else SHORT))
            if p=='eval':
                s.audit(tr,k,p);totals+=len(tr)
                emit('pair '+k,s.matched(bases[p],k,p))
                start,last,_=s.windows[p]
                ix=[i-start for i in range(start,last+1) if i==last or s.dates[i][:6]!=s.dates[i+1][:6]]
                emit('month '+k,(curve[ix]/1e8).tolist())
                stress=[]
                for opt in [dict(slip=.0015),dict(lag=2),dict(close=True),dict(cut=1.),
                            dict(days=40),dict(days=60),dict(days=10000)]:
                    other=s.run(k,p,**opt)[0]
                    stress.extend([other['cagr'],other['dd']])
                emit('stress '+k,stress)
        if p=='select':
            emit('chosen',{name:choose(results,keys) for name,keys in GROUPS.items()})
    for y in range(2019,2027):
        rows=[]
        for k in KEYS:
            a=s.run(k,str(y))[0]
            rows.append([a['ret'],a['dd']])
        emit('year '+str(y),rows)
    emit('audit',totals)
    print('TRAIL_AUDIT_OK',totals,flush=True)
    print('RS_COMPLETE',HASH.hexdigest(),flush=True)

if __name__=='__main__':
    try:summarize(Study(*training_input()))
    except Exception as exc:
        print('TRAIL_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
