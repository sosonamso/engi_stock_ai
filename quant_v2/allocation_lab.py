"""Research-only capital allocation experiments. No order, signal or ledger updates."""
from regime_mix import Mix,main,np,traceback,emit,account,difference,math,s,FEE,date
from b_flow_size import run as original

END='20261214'
PLANS='4 5 6 7 8 9 10 count tight scale6 scale7 scale8 scale10 both gentle reverse rank atr'.split()
COMBOS='B R V RV'.split()

def policy(key,br,shift=0):
    # When B waits, incremental rebound positions can use the normal 10-slot limit
    # for variable-count accounts. Fixed count accounts retain their cap.
    tier=2 if br>=.70+shift else 1 if br>=.60+shift else 0
    if key.isdigit():return int(key),1.
    if key in ('rank','atr'):return 10,1.
    if key.startswith('scale'):return int(key[5:]),(.6,.8,1.)[tier]
    n={'tight':(8,7,6),'reverse':(5,7,10)}.get(key,(10,7,5))[tier]
    cap={'both':(.6,.8,1.),'gentle':(.8,.9,1.)}.get(key,(1.,1.,1.))[tier]
    return (n if br>=.5 else 10),cap

def replay(rows,plan,combo,slip=.0005,cut=.3,lag=1,shift=0,proportional=False,wide=False,trim=False):
    cash=nav=peak=1e8;dd=busy=held=breaches=0;losses=0
    trims=0
    lots={};daily=[];trades={'B':[],'R':[],'V':[]}
    for t,(d,px,_,_) in enumerate(rows):
        reduce=set()
        if t>=lag:
            _,quotes,primary,p=rows[t-lag]
            key=p['choice'] if plan=='rolling' else plan
            n,cap=policy(key,p['br'],shift)
            if trim and lots:
                gate=cap if primary else .3 if trim=='protect' else 1.
                # Whole B positions only. Freeze the sale list at the prior close.
                marked=nav-cash
                for k in sorted(lots,key=lambda k:p['rank'].get(k,10**6),reverse=True):
                    if len(lots)-len(reduce)<=n and marked<=nav*gate+1e-6:break
                    if lots[k]['role']!='B':continue
                    marked-=lots[k]['initial']*lots[k]['mark']
                    reduce.add(k)
            prior=rows[t-1][1]
            free=n-len(lots)
            if free<0:breaches+=1
            if free>0 and not reduce:
                budget=max(0.,cash-(1-cap)*nav) if primary else cash
                slot=min(cap*nav*(1/n),budget/free)
                v=p.get('Vall' if wide else 'Vhotdown',[]) if 'V' in combo else []
                r=p.get('Rall',[]) if 'R' in combo else []
                room={role:2-sum(l['role']==role for l in lots.values()) for role in ('V','R')}
                orders=[('V',k,stop,0) for k,stop in v]+[('B',k,stop,i) for i,(k,stop) in enumerate(primary[:n])]+[('R',k,stop,0) for k,stop in r]
                for role,k,stop,i in orders:
                    if len(lots)>=n:break
                    if k in lots or (role!='B' and room[role]<=0):continue
                    q=px.get(k);y=prior.get(k)
                    if not q or not y or not quotes.get(k) or q[0]!=quotes[k][0] or q[0]!=y[0] or not 0<q[1]<=1.28*y[2]:continue
                    size=slot
                    if role!='B' and not proportional:size=min(.1*nav,slot)
                    if role=='B' and key=='rank':size=nav*(.15,.15,.12,.12,.12,.08,.08,.08,.05,.05)[i]
                    if role=='B' and key=='atr':size=nav*min(.2,1/stop/sum(1/a for _,a in primary))
                    unit=q[5]*(1+slip)*(1+FEE)
                    qty=math.floor(min(size,budget,cash)/unit)
                    if qty<1:continue
                    cash-=qty*unit;budget-=qty*unit
                    lots[k]=dict(segment=q[0],basis=q[1],initial=q[5]*qty,cost=unit*qty,mark=1.,
                                 pending=False,age=0,role=role,stop=stop,broken=False)
                    if role!='B':room[role]-=1
        assert cash>=-.01 and len(lots)<=10
        busy+=1-cash/nav;held+=len(lots)
        for k,p in list(lots.items()):
            row=px.get(k);p['age']+=1
            p['broken'] |= not row or row[0]!=p['segment']
            amt=None;end=t==len(rows)-1
            if p['broken']:
                if p['age']>=20 or end:
                    amt=p['initial']*p['mark']*(1-cut)*(1-s.tax(d)-FEE-slip)
                    losses+=1
            else:
                op,cl,hi,lo=[x/p['basis'] for x in row[1:5]]
                price=None
                if not (hi==lo and hi<.72*p['mark'] and not end):
                    if p['role']!='B':
                        if p['age']>=(1 if p['role']=='R' else 5) or end:price=cl
                    elif k in reduce:
                        price=op
                        trims+=1
                    elif p['pending']:price=op
                    elif hi>=1.15-1e-10:price=max(op,1.15)
                    elif p['age']>=20 or end:price=cl
                    elif cl<=1-p['stop']+1e-10:p['pending']=True
                if price is not None:amt=p['initial']*price*(1-slip)*(1-FEE-s.tax(d))
                p['mark']=cl
            if amt is not None:
                cash+=amt
                trades[p['role']].append(amt/p['cost']-1)
                del lots[k]
        old=nav;nav=cash+sum(p['initial']*p['mark'] for p in lots.values())
        daily.append(nav/old-1)
        peak=max(peak,nav);dd=min(dd,nav/peak-1)
    assert not lots and nav>0
    elapsed=(date.fromisoformat(rows[-1][0])-date.fromisoformat(rows[0][0])).days
    y=np.array(daily);a=np.array(sum(trades.values(),[]))
    stats=[100*(nav/1e8-1),100*((nav/1e8)**(365.25/elapsed)-1),100*dd,np.sqrt(252)*y.mean()/y.std() if y.std() else 0,
           100*busy/len(y),held/len(y),len(a),100*min(y),100*(a>0).mean(),100*a.mean(),100*a.min(),losses,breaches]
    for role in ('R','V'):
        x=trades[role]
        stats.extend([len(x),100*np.mean(x) if x else np.nan])
    if trim:stats.append(trims)
    return stats,y

def replayall(rows,w,tag,opt,plans,combos):
    runs={}
    for plan in plans:
        for c in combos:runs[plan,c]=replay(rows,plan,c,**opt)
    if not opt:
        for c,(r,v) in zip(COMBOS,[('off','off'),('all','off'),('off','hotdown'),('all','hotdown')]):
            ref=account(rows,0,len(rows)-1,r,v)[1]
            np.testing.assert_allclose(runs['10',c][1],ref,atol=1e-12)
        for n in range(4,11):
            rr=[(d,p,b[:n],{}) for d,p,b,_ in rows]
            np.testing.assert_allclose(runs[str(n),'B'][1],original(rr,n)[1],atol=1e-12)
    for (plan,c),(a,y) in runs.items():
        emit('alloc',w,tag,plan,c,values=a+difference(y,runs['10','B'][1])+difference(y,runs['10',c][1])+difference(y,runs[plan,'B'][1]))
        if tag=='std' and w=='pool':
            months={}
            for (d,*_),v in zip(rows,y):months[d[:6]]=months.get(d[:6],1.)*(1+v)
            emit('periods',plan,c,values=[100*(x-1) for x in months.values()])

class Lab(Mix):
    def observe(self,q,ref,raw,m,ranks,score):
        if q[0][0]>END:return
        super().observe([q[0]],ref,raw,m,ranks,score)
        self.rows[-1][3]['br']=self.br
    def finish(self,final):
        if self.rows[-1][0]<END:self.rows.append((final[0],final[1],[],{}))
        assert self.rows[-1][0]==END
        windows=[('pool','2022','2027'),('common','2023','2027'),('early','2022','2026'),('recent','2026','2027')]+[(str(i),str(i),str(i+1)) for i in range(2022,2026)]
        for w,lo,hi in windows:
            rows=[r for r in self.rows if lo<=r[0]<hi]
            print('SPAN',w,rows[0][0],rows[-1][0],len(rows))
            replayall(rows,w,'std',{},PLANS,COMBOS)
            if w!='pool':continue
            for key,opt in [('cost',dict(slip=.0015)),('loss',dict(cut=1)),('lag',dict(lag=2)),('wide',dict(wide=True)),('pro',dict(proportional=True)),('lo',dict(shift=-.03)),('hi',dict(shift=.03))]:
                replayall(rows,w,key,opt,PLANS,COMBOS)
if __name__=='__main__':
    try:main(Lab())
    except Exception as exc:
        print('ALLOC_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
