"""B exit research. Only aggregate diagnostics leave the runner. No order interfaces."""
import sys, math, traceback
from functools import lru_cache
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from payoff_study import panel
from entry_study import BASE,span
from breadth_study import emit

# Start from the same closing breadth and next-open ranking as B.
# name: (activation percentage, percent sold, runner rule, max age)
RULE={'B':(15,100,'X',20),'TP10':(10,100,'X',20),'TP18':(18,100,'X',20),
      'TP20':(20,100,'X',20),'BE10':(15,100,'BE10',20),
      'W40':(15,100,'W',40),'W60':(15,100,'W',60)}
for tp in [10,15]:
    for percent in [0,25,50,75]:
        for method in ['T3','T5','T8','I5','M5','M10','M20','L5','A2','A3','BE']:
            for horizon in [20,40,60]:
                RULE[f'{tp}-{percent}-{method}-{horizon}']=tp,percent,method,horizon
for tp in [10,15]:
    for method in ['T5','M5','M10','M20','L5','A2']:
        RULE[f'{tp}-50-{method}-open']=tp,50,method,10000
# Extra two-stage profit-taking: first sale at +10%, second at +15%, trail the last quarter.
for method in ['T5','M10','A2']:
    RULE['staged-'+method]=10,25,method,40
SIMPLE=['half','threeQ','noLift3','noLift5','red3','red5','weak3','weak5','fade','touch50']
LEARNED=[f'P{d}_{p}' for d in [3,5] for p in [40,50,60]]
FEE=.00015
EPS=1e-10
def spec(k):
    return RULE[k]
def mean(x):
    return float(np.mean(x)) if len(x) else None
def draw(x):
    v=np.r_[1e8,x]
    return np.min(v/np.maximum.accumulate(v)-1)
def daily(x):
    v=np.r_[1e8,x]
    return v[1:]/v[:-1]-1
class Simulator:
    def __init__(self,study):
        self.st=study
        self.b=study.ref.bars
        self.windows=dict(study.windows)
        self.windows['tf']=span(study.dates,'20220101','20261211')
        self.years=np.array([int(d[:4]) for d in study.dates])
        self.models={}
        self.risk={}
        self.base={}
        self.atr=study.ref.atr
        self.tax=study.ref.tax
        self.orders=study.orders
        self.end=len(self.b)-1
        self.days=study.dates

    @lru_cache(None)
    def tape(self,u,k):
        s=self.orders[u,k]
        op=self.b[u+1,s,1]
        seg=self.b[u,s,0]
        w=min(.12,max(.04,2*float(self.atr[u,s])))
        x=self.b[u+1:u+66,s]
        z=(x[:,1:5]/op).tolist()
        return ([(a[0]==seg,*v) for a,v in zip(x,z)],w)
    @lru_cache(None)
    def indicator(self,t,s,method):
        x=self.b[max(0,t-20):t+1,s]
        need=int(method[1:]) if method[0]=='M' else (6 if method=='L5' else 15)
        if len(x)<need or not np.all(x[-need:,0]==x[-1,0]):return 0.
        if method[0]=='M':
            return x[-int(method[1:]):,2].mean()
        if method=='L5':return x[-6:-1,4].min()
        if method[0]=='A':
            return (np.maximum(x[-14:,3],x[-15:-1,2])-np.minimum(x[-14:,4],x[-15:-1,2])).mean()
        raise ValueError(method)
    def values(self,u,k,d):
        x,w=self.tape(u,k)
        v=np.array([z[1:] for z in x[:d]])
        o,c,h,l=v.T
        close=c[-1]
        # Only completed bars including the decision close. No exit labels as features.
        return [(close-1)/w,(min(l)-1)/w,(max(h)-1)/w,(max(h)-close)/w,
                (close-o[-1])/w,(close-min(l))/(max(h)-min(l)+1e-8),
                np.mean(c<1),w, self.st.cap[u+d],(close-c[0])/w]
    def score(self,u,k,d):
        key=(u,k,d)
        if key not in self.risk:
            mod=self.models.get((self.years[u+d],d))
            self.risk[key]=mod.predict_proba([self.values(u,k,d)])[0,1] if mod else -1.
        return self.risk[key]
    def warn(self,u,k,d,c,w,peak,low,alert):
        # Strictly before a low touches the original stop, except touch50 diagnostic.
        if alert=='touch50':return c<=1-.5*w
        if low<=1-w+EPS:return False
        if alert=='half':return c<=1-.5*w
        if alert=='threeQ':return c<=1-.75*w
        if alert=='fade':return peak>=1.03 and c<=1-.25*w
        if alert[0]=='P':
            age,thr=alert[1:].split('_')
            return d==int(age) and self.score(u,k,d)>=int(thr)/100
        if d!=int(alert[-1]):return False
        if alert.startswith('red'):return c<1
        if alert.startswith('weak'):return c<=1-.5*w
        if alert.startswith('noLift'):return c<.99 and peak<1.02
        raise ValueError('unknown alert')

    def path(self,u,k,qty,last,name,alert='',slip=.0005):
        # Simulate the lifecycle in order. Only today's payment is released to the account.
        tp,pct,mode,limit=spec(name)
        goal=1+tp/100
        tape,w=self.tape(u,k)
        s=self.orders[u,k]
        op=self.b[u+1,s,1]
        remaining=qty; paid=0.; mark=1.; peak=low=1.
        locked_out=active=frozen=extended=False
        pend=0; line=1-w; first=0; high=0.;tr=0.;staged=False
        cost=(1+slip)*(1+FEE)
        legs=[]
        for age,(ok,o,c,h,l) in enumerate(tape,1):
            t=u+age
            if t>last:break
            if age==65 and t<last and len(tape)==65:
                # Lazily extend paths for the no-timeout runners only.
                seg=self.b[u,s,0]
                raw=self.b[t+1:,s]
                tape.extend([(a[0]==seg,*v) for a,v in zip(raw,(raw[:,1:5]/op).tolist())])
            reason=0;cash=0.;px=0.
            frozen=frozen or not ok
            end=limit if active or extended else 20
            if frozen:
                if age>=end or t==last:
                    reason=4;cash=remaining*mark*.70*(1-self.tax[t]-FEE-slip)
                    remaining=0
            else:
                locked_out=(h==l and h<.72*mark and t!=last)
                net=(1-slip)*(1-FEE-self.tax[t])
                prior=mark;mark=c
                if not locked_out:
                    if pend:
                        reason=pend;px=o
                    elif active and mode=='I5' and l<=high*.95+EPS:
                        # Stop placed before the session using only yesterday's through-high.
                        reason=5;px=min(o,high*.95)
                    else:
                        peak=max(peak,h);low=min(low,l)
                        if not active and h>=goal-EPS:
                            active=True;first=age;high=h
                            q=qty if pct==100 else int(qty*pct//100)
                            if q==remaining:
                                reason=2;px=max(goal,o)
                            else:
                                cash+=q*max(goal,o)*net;remaining-=q
                        if not reason and name.startswith('staged') and active and not staged and h>=1.15-EPS:
                            q=qty//2;cash+=q*max(1.15,o)*net;remaining-=q;staged=True
                        if mode=='W' and age==20 and prior>cost:extended=True
                        end=limit if active or extended else 20
                        if not reason:
                            if age>=end or t==last:
                                reason=3 if age>=end else 6;px=c
                            elif c<=line+EPS:pend=1
                            elif active:
                                high=max(high,h)
                                if mode[0]=='T':tr=high*(1-int(mode[1:])/100)
                                elif mode in ('M5','M10','M20','L5'):tr=self.indicator(t,s,mode)/op
                                elif mode[0]=='A':tr=max(tr,high-int(mode[1])*self.indicator(t,s,mode)/op)
                                elif mode=='BE':tr=1.
                                if tr>0 and c<=tr+EPS:pend=5
                            elif mode=='BE10' and peak>=1.10-EPS and c<=1+EPS:pend=5
                            elif alert and self.warn(u,k,age,c,w,peak,low,alert):pend=7
                    if reason:
                        cash+=remaining*px*net;remaining=0
                elif c<=line+EPS:pend=1
            paid+=cash
            legs.append((cash,remaining*mark))
            if reason:
                assert remaining==0
                return legs,(paid/(qty*cost)-1,reason,age,first,peak,low,qty)
        raise ValueError('missing exit')

    def simulate(self,name='B',window='full',alert='',slip=.0005):
        a,b,powr=self.windows[window];cash=nav=1e8;lots={};closed={};curve=[];usage=0.
        for t in range(a,b+1):
            slots=10-len(lots)
            if t>a and slots and self.st.cap[t-1] and cash>0:
                budget=min(nav/10,min(cash,max(0.,nav-(nav-cash)))/slots)
                for k,s in enumerate(self.orders[t-1]):
                    if len(lots)==10:break
                    if s<0 or s in lots:continue
                    seg,op,_,_,_,nom=self.b[t,s]
                    if not(seg==self.b[t-1,s,0] and nom>0 and op>0 and op<=1.28*self.b[t-1,s,2]):continue
                    unit=nom*(1+slip)*(1+FEE);qty=int(min(cash,budget)/unit)
                    if qty<=0:continue
                    cash-=qty*unit
                    legs,row=self.path(t-1,k,qty,b,name,alert,slip)
                    closed[t-1,k]=row
                    lots[s]=iter([(p*nom,q*nom) for p,q in legs])
            assert cash>-.01 and len(lots)<=10
            usage+=1-cash/nav;mtm=0.;done=[]
            for s,it in lots.items():
                amount,value=next(it);cash+=amount;mtm+=value
                if value==0:done.append(s)
            for s in done:del lots[s]
            nav=cash+mtm;curve.append(nav)
        assert not lots and nav>0
        v=np.array(curve)
        r,y,d,f,_,_,_=np.array(list(closed.values())).T
        stats=[(nav/1e8)**powr-1,draw(v),len(r),np.mean(r>0),r.mean(),mean(r[r>0]),mean(r[r<0]),
               d.mean(),usage/len(v),nav,int(sum(f>0)),int(sum(y==7)),int(sum(y==1)),
               int(sum(d>20)),np.median(r),min(r),int(sum(y==5)),int(sum(y==4)),int(sum(y==6))]
        return stats,v,closed

    def train(self,base):
        for d in [3,5]:
            rec=[]
            for (u,k),(r,y,age,first,p,l,q) in base.items():
                if y==6 or age<=d:continue
                x,w=self.tape(u,k)
                if not all(j[0] for j in x[:d]) or min(z[4] for z in x[:d])<=1-w+EPS:continue
                rec.append((u,k,u+d,u+age,int(y==1)))
            pred=[];actual=[];annual=[]
            for yr in range(2022,2027):
                pivot=np.where(self.years==yr)[0][0]
                past=[z for z in rec if z[3]<pivot and z[0]+20<pivot]
                sample=[z for z in rec if self.years[z[2]]==yr]
                if not sample or not past or len(set(z[4] for z in past))<2:continue
                model=make_pipeline(StandardScaler(),LogisticRegression(C=.04,solver='lbfgs',max_iter=1000))
                model.fit([self.values(i,j,d) for i,j,*_ in past],[z[4] for z in past])
                self.models[yr,d]=model
                qq=[self.score(i,j,d) for i,j,*_ in sample]
                yy=[z[4] for z in sample]
                pred+=qq;actual+=yy
                annual.append([yr,len(past),len(sample),sum(yy),roc_auc_score(yy,qq) if 0<sum(yy)<len(yy) else None])
            if len(set(actual))>1:
                emit('ml'+str(d),[len(actual),sum(actual),roc_auc_score(actual,pred),
                                   np.mean((np.array(pred)-actual)**2),annual])

    def match(self,base,name='B',alert='',target_only=True,last=None):
        if last is None:last=self.end
        samples=[]
        for (u,k),(r,y,age,first,p,l,q) in base.items():
            if target_only and y!=2:continue
            legs,(nr,ny,nd,nf,npk,_,_)=self.path(u,k,q,last,name,alert)
            if not target_only and ny!=7:continue
            samples.append((r,y,age,nr,ny,nd,npk,nf))
        if not samples:return [0]*23
        r,y,a,nr,ny,na,pk,nf=np.array(samples).T
        diff=nr-r
        better=diff>1e-8
        return [len(r),int(sum(y==1)),int(sum(y==2)),int(sum(r>0)),int(sum(nr>0)),
            mean(r),mean(nr),mean(diff),np.median(diff),sum(better),sum(diff< -1e-8),
            mean(na-a),int(sum(nr>=.2)),int(sum(nr>=.3)),min(nr),max(nr),
            int(sum(y==3)),int(sum(ny==6)),int(sum(ny==4)),int(sum(nr<0)),
            mean(nr[y==1]-r[y==1]),mean(nr[r>0]-r[r>0]),int(sum((y==1)&better))]

    def describe(self,base):
        prof=[(u,k,row) for (u,k),row in base.items() if row[1]==2]
        for horizon in [20,40,60]:
            highs=[];remainder=[];short=broken=0
            for u,k,row in prof:
                x,_=self.tape(u,k)
                if self.end-u<horizon:short+=1;continue
                if not all(b[0] for b in x[:horizon]):broken+=1;continue
                highs.append(max(b[3] for b in x[:horizon]))
                remainder.append(x[horizon-1][2])
            peaks=np.array(highs);closes=np.array(remainder)
            emit('high'+str(horizon),[len(prof),len(highs),short,broken,
                *[sum(peaks>=q-EPS) for q in [1.2,1.3,1.5]],sum(closes>=1.15-EPS),sum(closes<1),mean(closes-1)])
        stop=np.array([z for z in base.values() if z[1]==1])
        if len(stop):
            peak=stop[:,4]
            emit('priorStop',[len(peak),*[sum(peak>=1+q/100-EPS) for q in [1,2,3,5,8,10]],sum(stop[:,2]<=5)])
        for d in [3,5,10]:
            eligible=[]
            for (u,k),(r,y,age,*_) in base.items():
                if y==6 or age<=d:continue
                x,w=self.tape(u,k)
                if not all(j[0] for j in x[:d]) or min(z[4] for z in x[:d])<=1-w+EPS:continue
                c=x[d-1][2];h=max(z[3] for z in x[:d])
                eligible.append((r,y,c,(c-1)/w,h))
            if not eligible:continue
            r,y,c,v,h=np.array(eligible).T
            for name,bucket in [('all',c>0),('weak',v<=-.5),('soft',(v>-.5)&(c<1)),('green',c>=1),
                                ('noLift',(c<.99)&(h<1.02))]:
                emit('state/'+str(d)+'/'+name,[sum(bucket),sum(y[bucket]==1),sum(y[bucket]==2),
                                                sum(r[bucket]>0),mean(r[bucket]),mean(c[bucket]-1)])

    def summarize(self,tag,name,alarm,window):
        st,v,c=self.simulate(name,window,alarm)
        a,b,p=self.windows[window]
        ref,bn,base=self.base[window]
        yy=self.years[a:b+1];month=np.array([s[:6] for s in self.days[a:b+1]])
        idx=np.r_[np.where(month[1:]!=month[:-1])[0],len(v)-1]
        r=daily(v[idx]);rr=daily(bn[idx])
        yrstats=[]
        for y in np.unique(yy):
            parts=np.where(yy==y)[0];i=parts[0];j=parts[-1]
            start=v[i-1] if i else 1e8
            yrstats.append([y,v[j]/start-1,draw(v[i:j+1]/start*1e8),v[j]/1e8])
        # Paired circular blocks of contiguous 20-trading-day account returns.
        diff=np.log1p(daily(v))-np.log1p(daily(bn));n=len(v)
        gen=np.random.default_rng(20261211)
        starts=gen.integers(0,n,size=(3000,(n+19)//20))
        block=(starts[:,:,None]+np.arange(20))%n
        delta=diff[block.reshape(3000,-1)[:,:n]].sum(1)*p
        ci=np.expm1(np.quantile(delta,[.025,.975]))
        costs=self.simulate(name,window,alarm,.0015)[0]
        emit('check/'+window+'/'+tag,[st,yrstats,[len(r),sum(r>0),sum(r>rr+1e-9),sum(r<rr-1e-9),
                         *ci,float(np.mean(delta>1e-9)),costs[0],costs[1]]])
        if window=='full':emit('month/'+tag,v[idx]/1e8)

def choose(table,ref,ix=0):
    # Select in 2019-23 alone, with a maximum two percentage-point incremental drawdown.
    eligible=[k for k,z in table.items() if z[1]>=ref[1]-.02 and z[2]>=ref[2]*.6]
    return max(eligible,key=lambda k:table[k][ix]) if eligible else 'B'

def analyze(st,real=True):
    s=Simulator(st)
    for win in ['full','select','eval','check','ytd','tf']:
        s.base[win]=s.simulate(window=win)
        stats,nav,closed=s.base[win]
        if win!='tf':
            prev,curve,trades=st.run(BASE,win)
            np.testing.assert_allclose(nav,curve,rtol=1e-9,atol=1e-4)
            assert len(closed)==prev['trades']
            np.testing.assert_allclose([row[:3] for row in closed.values()],
                                       [trades[u,k] for u,k in closed],atol=1e-8)
        emit('base/'+win,stats)
    base=s.base['full'][2]
    if real:
        np.testing.assert_allclose([len(base),sum(z[1]==1 for z in base.values()),sum(z[1]==2 for z in base.values()),
                      s.base['full'][1][-1]],[929,270,220,489430961.0849048],rtol=1e-7)
    s.describe(base);s.train(base)
    table={};scores={}
    for name in RULE:
        train=s.simulate(name,'select')[0];table[name]=train
        # Other windows only reported for audit. They are not inputs to choose().
        full=s.simulate(name)[0];out=s.simulate(name,'eval')[0];scores[name]=full
        emit('grid/'+name,[train[:5],out[:5],full[:11]])
    part={k:v for k,v in table.items() if 0<spec(k)[1]<100}
    best=choose(table,table['B']);partial=choose(part,table['B'])
    p15=choose({k:v for k,v in part.items() if spec(k)[0]==15},table['B'])
    fulltop=max(scores,key=lambda k:scores[k][0])
    fullpartial=max(part,key=lambda k:scores[k][0])
    fullavg=max(scores,key=lambda k:scores[k][4])
    fullwin=max(scores,key=lambda k:scores[k][3])
    emit('winners',[best,partial,p15,fulltop,fullpartial,fullavg,fullwin])
    alarmTable={'none':table['B']}
    for signal in SIMPLE+LEARNED:
        m=s.simulate('B','select',signal)[0]
        if signal in SIMPLE and signal!='touch50':alarmTable[signal]=m
        label='tf' if signal in LEARNED else 'full'
        emit('alarm/'+signal,[m,s.simulate('B',label,signal)[0],s.simulate('B','eval',signal)[0],
                            s.match(s.base[label][2],alert=signal,target_only=False),
                            s.match(s.base['eval'][2],alert=signal,target_only=False)])
    alarm=choose(alarmTable,table['B'])
    early=choose({k:v for k,v in alarmTable.items() if k!='none'},table['B'])
    emit('alarmBest',[alarm,early])
    # A fixed validation comparison for a combined early exit and a 15% half sale.
    if early!='B':
        stt=s.simulate('15-50-T5-40','eval',early)[0]
        emit('joint',[stt,s.simulate('15-50-T5-40','full',early)[0]])
    keys=['B','BE10','TP18','TP20','W40','W60','10-50-T5-40','15-50-T5-40','15-50-T5-20',
          '15-50-M5-40','15-50-M10-40','15-50-M20-40','15-50-I5-40','15-50-A2-40',
          '15-50-L5-40','15-50-BE-40','staged-T5','15-50-T5-open','15-50-M10-open','15-50-M20-open','15-50-T5-60','10-50-T5-20','10-50-M10-40',best,partial,p15,fulltop,fullpartial,fullavg,fullwin]
    checks={key:(key,'') for key in keys}
    for key in checks:
        if spec(key)[0]==15 or key.startswith('10-') or key.startswith('staged'):
            emit('match/'+key,[s.match(base,key),s.match(s.base['eval'][2],key,last=s.windows['eval'][1])])
    if early!='B':
        for m in {'B',best,partial,p15}:
            checks[m+'+'+early]=(m,early)
    for m in ['B',best,partial]:
        for signal in ['P3_50','P5_50']:
            checks[m+'+'+signal]=(m,signal)
    for tag,(key,warning) in checks.items():
        for window in ['full','eval']:
            s.summarize(tag,key,warning,window)
    print('TRAILING_OK',flush=True)

def tests():
    from entry_study import Study
    d=np.arange('2018-12-01','2026-12-12',dtype='datetime64[D]')
    dates=[str(x).replace('-','') for x in d[np.is_busday(d)]]
    n=len(dates)
    b=np.tile([1,100,100,102,98,100],(n,11,1)).astype(float)
    orders=np.tile(np.arange(10,dtype=np.int32),(n,1))
    u=dates.index('20220207')
    def make():
        return Simulator(Study(b,dates,orders,np.full((n,11),.03),np.ones(n)))
    def line(key,signal=''):
        return make().path(u,0,100,n-1,key,signal)
    assert line('B')[1][1:3]==(3,20)
    b[u+1,0,1:5]=[100,115,116,97]
    b[u+2,0,1:5]=[118,114,121,111]
    b[u+3,0,1:5]=[113,112,114,110]
    legs,row=line('15-50-T5-40')
    assert row[1:4]==(5,3,1) and abs(legs[0][1]-57.5)<1e-8
    net=lambda i:(1-.0005)*(1-FEE-make().tax[u+i])
    assert abs(legs[0][0]-57.5*net(1))<1e-8 and abs(legs[1][0])<1e-9
    assert abs(legs[2][0]-56.5*net(3))<1e-8
    assert line('15-50-I5-40')[1][1:3]==(5,3)
    assert line('B')[1][1:3]==(2,1)
    b[u+2:u+83,0,1:5]=[115,115,115,115]
    assert line('15-50-T5-40')[1][1:3]==(3,40)
    assert line('15-50-T5-open')[1][1:3]==(5,84)
    b[u+1:u+83,0,1:5]=[100,98,101,97]
    b[u+3,0,2:5]=[96,101,95]
    assert line('B','weak3')[1][1:3]==(7,4)
    b[u+1,0,4]=93
    assert line('B','weak3')[1][1:3]==(3,20)
    b[u+3,0,2:5]=[93,101,93]
    assert line('B','weak3')[1][1:3]==(1,4)
    s=make()
    st,nav,data=s.simulate()
    np.testing.assert_allclose(nav,s.st.run(BASE,'full')[1],rtol=1e-9)
    print('TRAILING_TESTS_OK',flush=True)
if __name__=='__main__':
    try:
        if '--test' in sys.argv:tests()
        else:
            study=panel()[0]
            study.check('full')
            analyze(study)
    except Exception as exc:
        print('TRAILING_ERROR',type(exc).__name__,[(a.name,a.lineno) for a in traceback.extract_tb(exc.__traceback__)],flush=True)
        sys.exit(1)
