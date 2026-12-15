"""Fixed B only. No dashboard or ledger writes. Aggregate comparisons only."""
from rebound import main,flows,investor_input,portfolio,emit,blocks,horizon,np,traceback,math,s,FEE,date
from collections import defaultdict

END='20261214'
def run(rows,n,unit=None,slip=.0005,cut=.3,lag=1):
    cash=nav=peak=1e8
    dd=busy=frozen=0
    lots={};daily=[];trades=[];buys=[]
    for i,(d,px,_,_) in enumerate(rows):
        if i>=lag and len(lots)<n:
            _,signal,orders,_=rows[i-lag]
            prior=rows[i-1][1]
            size=min((unit or 1/n)*nav,cash/(n-len(lots)))
            for k,stop,*target in orders:
                if len(lots)==n:break
                if k in lots:continue
                p=px.get(k);y=prior.get(k)
                if not p or not y or not signal.get(k) or p[0]!=signal[k][0] or p[0]!=y[0] or not 0<p[1]<=1.28*y[2]:continue
                cost=p[5]*(1+slip)*(1+FEE)
                qty=math.floor(min(size,cash)/cost)
                if qty<1:continue
                cash-=qty*cost
                lots[k]=dict(seg=p[0],basis=p[1],initial=p[5]*qty,cost=cost*qty,mark=1.,
                    target=target[0] if target else 1.15,pending=False,age=0,stop=stop,broken=False)
                buys.append((i,k))
        assert len(lots)<=n and cash>=-.01
        busy+=1-cash/nav
        for k,p in list(lots.items()):
            row=px.get(k);p['age']+=1
            p['broken'] |= not row or row[0]!=p['seg']
            amt=None
            end=i+1==len(rows)
            if p['broken']:
                if p['age']>=20 or end:
                    amt=p['initial']*p['mark']*(1-cut)*(1-s.tax(d)-FEE-slip)
                    frozen+=1
            else:
                op,cl,hi,lo=[x/p['basis'] for x in row[1:5]]
                price=None
                if not (hi==lo and hi<.72*p['mark'] and not end):
                    if p['pending']:price=op
                    elif hi>=p['target']-1e-10:price=max(op,p['target'])
                    elif p['age']>=20 or end:price=cl
                    elif cl<=1-p['stop']+1e-10:p['pending']=True
                if price is not None:amt=p['initial']*price*(1-slip)*(1-FEE-s.tax(d))
                p['mark']=cl
            if amt is not None:
                cash+=amt;trades.append(amt/p['cost']-1);del lots[k]
        old=nav;nav=cash+sum(p['initial']*p['mark'] for p in lots.values())
        daily.append(nav/old-1);peak=max(peak,nav);dd=min(dd,nav/peak-1)
    assert not lots and len(trades)==len(buys)
    days=(date.fromisoformat(rows[-1][0])-date.fromisoformat(rows[0][0])).days
    a=np.array(trades);y=np.array(daily)
    return [100*(nav/1e8-1),100*((nav/1e8)**(365.25/days)-1),100*dd,
            np.sqrt(252)*y.mean()/y.std() if y.std() else 0,len(a),100*busy/len(y),100*min(y),
            100*(a>0).mean(),100*a.mean(),100*a.min(),frozen],y,set(buys)

def compare(y,b):
    log=np.log1p(y)-np.log1p(b)
    chunks=np.add.reduceat(log,np.arange(0,len(y),20))
    return [100*np.expm1(log.sum()),100*np.expm1(np.sort(chunks)[:-2].sum()),*blocks(100*log,np.arange(len(y)))[1:]]

def reorder(top,flags):
    return sorted(top,key=lambda z:not flags.get(z[0],False))

class Size:
    def load(self,store,key):
        self.flow=flows(store,key,sorted(investor_input.DATES))
        self.rows=[];self.events=[];self.count=defaultdict(list)
    def observe(self,q,ref,raw,m,ranks,score):
        d,px,keys,x,_=q[0]
        if d>END:return
        order=np.argsort(ranks)[:10]
        top=[(keys[i],float(np.clip(2*x[i,32],.04,.12))) for i in order] if m>=3 else []
        variants={'B':top}
        self.rows.append((d,px,top,variants))
        if not top or d<'2023' or d==END:return
        t=len(self.rows)-1
        for mode,n,lag in [('P5',5,1),('C5',5,0),('C1',1,0),('P1',1,1),('P3',3,1),('P10',10,1),('P20',20,1)]:
            flags={};known=set()
            for k,_ in top:
                vals=[]
                for j in range(lag,lag+n):
                    day,prices,_,_=self.rows[t-j]
                    f=self.flow.get(day,{}).get(k[1].decode())
                    if f is None or not prices.get(k) or prices[k][0]!=px[k][0]:break
                    vals.append(f)
                if len(vals)==n:
                    known.add(k);flags[k]=min(np.sum(vals,axis=0))>0
            alt=reorder(top,flags)
            variants[mode]=alt
            self.count[mode].append((d,len(known),sum(flags.values()),alt!=top))
            if mode=='P5':
                variants['known']=known
                variants['yes']={k for k in flags if flags[k]}
                variants['complete']=alt if len(known)==10 else top
                variants['only']=[item for item in alt if item[0] in variants['yes']]
                if not 0<sum(flags.values())<len(known):continue
                for h in (1,5,10,20):
                    if len(q)<=h or q[h][0]>END:continue
                    y=horizon(q,h)
                    def group(ok):return [y[i] for i in order if keys[i] in known and bool(flags[keys[i]])==ok and np.isfinite(y[i])]
                    a,b=group(True),group(False)
                    if a and b:self.events.append((d,q[h][0],t,h,np.mean(a),np.mean(b)))
    def finish(self,final):
        if self.rows[-1][0]<END:self.rows.append((final[0],final[1],[],{}))
        assert self.rows[-1][0]==END
        for mode,obs in self.count.items():
            emit('coverage','full',mode,values=[len(obs),sum(r[1] for r in obs),sum(r[2] for r in obs),sum(r[3] for r in obs),sum(r[1]==10 for r in obs)])
        windows=[('full','2023','2027'),('early','2023','2026'),('recent','2026','2027')]+[(str(j),str(j),str(j+1)) for j in range(2023,2026)]+[('legacy','2022','2027')]
        for w,lo,hi in windows:
            rows=[r for r in self.rows if lo<=r[0]<hi]
            print('PERIOD',w,rows[0][0],rows[-1][0],len(rows))
            _,ref=portfolio(rows,0,len(rows)-1)
            np.testing.assert_allclose(run(rows,10)[1],ref,atol=1e-12)
            if w!='legacy':
                for h in [1,5,10,20]:
                    sub=[r for r in self.events if lo<=r[0] and r[1]<hi and r[3]==h]
                    if not sub:continue
                    _,_,t,_,a,b=map(np.array,zip(*sub))
                    emit('pair',w,h,values=[len(t),a.mean(),b.mean(),(a-b).mean(),*blocks(a-b,t)[1:]])
            modes=['B'] if w=='legacy' else ['B','P5','C5','C1','P1','P3','P10','P20','complete','only']
            for tag,opt in [('std',{}),('cash',dict(unit=.1)),('cost',dict(slip=.0015)),('fill',{}),('loss',dict(cut=1)),('delay',dict(lag=2))]:
                if tag!='std' and (w.isdigit() or w=='legacy'):continue
                for n in [3,5,10]:
                    for mode in (modes if tag=='std' else ['B','P5','C5']):
                        panel=[(d,p,v.get(mode,b)[:10 if tag=='fill' else n],{}) for d,p,b,v in rows]
                        a,y,buys=run(panel,n,**opt)
                        if mode=='B':base=y;orig=buys
                        yes=sum(k in rows[i-opt.get('lag',1)][3].get('yes',set()) for i,k in buys)
                        emit('sizing',w,tag,n,mode,values=a+[len(buys-orig),yes]+compare(y,base)+compare(y,ref))
                        if tag=='std' and w=='full' and mode in ('B','P5','C5','C1'):
                            for month in sorted({d[:6] for d,*_ in rows}):
                                ys=[r for r,v in zip(y,rows) if v[0].startswith(month)]
                                emit('monthly',month,n,mode,values=[100*(np.prod(1+np.array(ys))-1)])
            if w=='full':
                rng=np.random.default_rng(20261215)
                stats=defaultdict(list)
                for j in range(200):
                    alt=[]
                    for d,p,b,v in rows:
                        order=b.copy()
                        if b:
                            ix=set(rng.choice(10,len(v.get('yes',[])),replace=False))
                            order=[b[i] for i in sorted(range(10),key=lambda i:i not in ix)]
                        alt.append((d,p,order,{}))
                    for n in [3,5,10]:
                        a,_,_=run([(d,p,o[:n],v) for d,p,o,v in alt],n)
                        stats[n].append(a[1])
                for n,z in stats.items():emit('shuffle',w,n,values=[len(z),*np.percentile(z,[5,50,95])])
if __name__=='__main__':
    try:main(Size())
    except Exception as exc:
        print('SIZE_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
