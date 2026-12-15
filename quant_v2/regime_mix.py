"""Paired regime tests with one shared inventory. No production imports this module."""
from korea_trend import Template, main, np, traceback
from rebound import blocks, emit, horizon, portfolio, FEE, s, math, date

def account(stream,start,end,R='off',V='off',life=5,slots=2,slip=.0005,cut=.3,lag=1,limit=1.28,last=False):

    """Signal list is constructed at close. Entries precede all sales. No intraday recycling."""
    vr=[];rr=[]
    cash=nav=peak=1e8;dd=0.;lots={};returns=[];extra=[];frozen=busy=0
    curve=[];active=[];returns_by_day=[]
    for t in range(start,end+1):
        d,px,_,_=stream[t]
        if t>=start+lag and len(lots)<10:
            _,quotes,primary,picks=stream[t-lag]
            prior=stream[t-1][1]
            vs=picks.get('V'+V,[])
            rs=picks.get('R'+R,[])
            room={'V':slots,'R':2}
            for pos in lots.values():
                if pos['extra']:room[pos['extra']]-=1
            groups=[('V',vs),('',primary),('R',rs)]
            if last:groups.reverse()
            slot=min(.1*nav,cash/(10-len(lots)))
            for role,k,stop in ((r,k,v) for r,g in groups for k,v in g):
                if len(lots)==10:break
                if role and room[role]<=0:continue
                if k in lots:continue
                p=px.get(k);y=prior.get(k)
                if not p or not y or not quotes.get(k) or p[0]!=quotes[k][0] or p[0]!=y[0] or not 0<p[1]<=(limit if role else 1.28)*y[2]:continue
                unit=p[5]*(1+slip)*(1+FEE)
                qty=math.floor(min(slot,cash)/unit)
                if qty<1:continue
                cash-=qty*unit
                lots[k]=dict(segment=p[0],basis=p[1],initial=p[5]*qty,cost=unit*qty,mark=1.,
                    pending=False,age=0,extra=role,stop=stop,broken=False)
                if role:room[role]-=1
        assert cash>=-.01 and len(lots)<=10
        busy+=1-cash/nav
        active.append(sum(bool(p['extra']) for p in lots.values()))
        for k,p in list(lots.items()):
            row=px.get(k);p['age']+=1
            p['broken'] |= not row or row[0]!=p['segment']
            amt=None
            if p['broken']:
                if p['age']>=20 or t==end:
                    amt=p['initial']*p['mark']*(1-cut)*(1-s.tax(d)-FEE-slip)
                    frozen+=1
            else:
                op,cl,hi,lo=[x/p['basis'] for x in row[1:5]]
                price=None
                if not (hi==lo and hi<.72*p['mark'] and t!=end):
                    if p['extra']:
                        if p['age']>=(1 if p['extra']=='R' else life) or t==end:price=cl
                    elif p['pending']:price=op
                    elif hi>=1.15-1e-10:price=max(op,1.15)
                    elif p['age']>=20 or t==end:price=cl
                    elif cl<=1-p['stop']+1e-10:p['pending']=True
                if price is not None:amt=p['initial']*price*(1-slip)*(1-FEE-s.tax(d))
                p['mark']=cl
            if amt is not None:
                cash+=amt
                ret=amt/p['cost']-1;returns.append(ret)
                if p['extra']:(vr if p['extra']=='V' else rr).append(ret)
                del lots[k]
        old=nav
        nav=cash+sum(p['initial']*p['mark'] for p in lots.values())
        returns_by_day.append(nav/old-1)
        peak=max(peak,nav);dd=min(dd,nav/peak-1)
        curve.append(nav)
    assert not lots and nav>0
    elapsed=(date.fromisoformat(stream[end][0])-date.fromisoformat(stream[start][0])).days
    y=np.array(returns_by_day)
    stats=[100*(nav/1e8-1),100*((nav/1e8)**(365.25/elapsed)-1),100*dd,len(returns),100*busy/len(y),
           frozen,100*min(y),np.sqrt(252)*y.mean()/y.std() if y.std() else 0]
    for a in [rr,vr]:
        stats.extend([len(a),100*np.mean(a) if a else np.nan,100*min(a) if a else np.nan])
    return stats,y

def difference(y,base):
    log=np.log1p(y)-np.log1p(base)
    chunks=np.add.reduceat(log,np.arange(0,len(y),20))
    return [100*np.expm1(log.sum()),100*np.expm1(np.sort(chunks)[:-2].sum()),
            *blocks(100*log,np.arange(len(y)))[1:]]

class Mix(Template):
    def observe(self,q,ref,raw,m,ranks,score):
        # Extract the same template on both sides of the market gate. Only current frame.
        t=len(self.rows)
        super().observe([q[0]],ref,raw,3,ranks,score)
        d,px,keys,x,_=q[0]
        _,_,top,p=self.rows[-1]
        a,b=(x[:,[20,21]]>0).mean(axis=0)
        allow=a>=.5
        assert allow==(m>=3)
        weak=self.br is not None and a<=self.br
        self.br=a
        band='crash' if a<.2 else 'soft' if a<.5 else 'mid' if a<.7 else 'hot'
        slope='down' if weak else 'up'
        long='high60' if b>=.65 else 'low60' if b<=.35 else 'mid60'
        state='on' if allow else 'off'
        prior=np.array([self.prev.get(k,-1)>=90 for k in keys])
        self.prev=dict(zip(keys,score))
        prev=[(keys[i],0.) for i in np.argsort(ranks) if prior[i]][:10]
        V=p['vcp'];R=prev if weak and not allow else []
        picks={'break':p['break']}
        if not allow and weak:
            picks['Rall']=R
            picks['R'+band]=R
            picks['Rmarket'+band]=top
            picks['Rmatched']=top[:len(R)]
            picks['R'+long]=R
        if not allow and not weak:picks['Rrise']=prev
        if allow:
            for k in ['all',band,slope,long,band+slope]:picks['V'+k]=V
            picks['Vcontrol']=top[:len(V)]
        else:picks['Vwait']=V
        self.rows[-1]=(d,px,top if allow else [],picks)
        for name,signal,hs in [('V',V,(1,5,10,20)),('R',prev if not allow else [],(1,3,5))]:
            if not signal:continue
            for h in hs:
                if len(q)<=h:continue
                y=horizon(q,h)
                ids={k:i for i,k in enumerate(keys)}
                sample=y[[ids[k] for k,_ in signal]]
                valid=sample[np.isfinite(sample)]
                if not len(valid):continue
                comp=y[[ids[k] for k,_ in top if k not in {s[0] for s in signal}]]
                diff=valid.mean()-np.nanmean(comp) if np.isfinite(comp).any() else np.nan
                for group in [state,state+slope,band,band+slope,state+long,state+slope+long]:
                    self.events[name,group,h].append((t,d,q[h][0],len(valid),valid.sum(),(valid>0).sum(),valid.mean(),diff))
    def finish(self,final):
        self.rows.append((final[0],final[1],[],{}))
        print('LIMITS',self.rows[0][0],final[0],len(self.rows))
        windows=[('pool','2022','2027'),('early','2022','2026'),('recent','2026','2027')]
        windows += [(str(y),str(y),str(y+1)) for y in range(2022,2026)]
        for w,lo,hi in windows:
            idx=[i for i,r in enumerate(self.rows) if lo<=r[0]<hi]
            if len(idx)<2:continue
            for (name,g,h),events in self.events.items():
                if w.isdigit() and h!=(1 if name=='R' else 5):continue
                ev=[r for r in events if lo<=r[1] and r[2]<hi]
                if not ev:continue
                t,_,_,n,total,win,av,diff=map(np.array,zip(*ev))
                ok=np.isfinite(diff)
                emit('market',w,name,g,h,values=[n.sum(),len(t),total.sum()/n.sum(),100*win.sum()/n.sum(),
                    av.mean(),np.median(av),*blocks(av,t)[1:],ok.sum(),diff[ok].mean() if ok.any() else np.nan,
                    *blocks(diff,t)[1:]])
            for tag,opt in [('std',{}),('cost',dict(slip=.0015)),('gap',dict(cut=1)),
                            ('cap',dict(limit=1.03)),('single',dict(slots=1)),('delay',dict(lag=2))]:
                if tag!='std' and w.isdigit():continue
                def run(r,v,h=5,last=False):
                    return account(self.rows,idx[0],idx[-1],r,v,h,last=last,**opt)
                _,base=run('off','off')
                _,rb=run('all','off')
                if not opt:
                    for code,y in [('base',base),('Rall',rb)]:
                        _,ref=portfolio(self.rows,idx[0],idx[-1],code,1)
                        np.testing.assert_allclose(y,ref,atol=1e-12)
                def log(label,r,v,h=5,last=False):
                    a,y=run(r,v,h,last)
                    emit('mix',w,tag,label,values=a+difference(y,base)+difference(y,rb))
                log('B','off','off')
                for r in 'all crash soft marketcrash marketsoft rise matched low60 mid60 high60'.split():
                    log('R'+r,r,'off')
                for v in 'all mid hot up down high60 mid60 low60 midup middown hotup hotdown wait control'.split():
                    log('V'+v,'off',v)
                    if v!='wait':log('T'+v,'all',v)
                for h in [1,10,20,40]:
                    log('H'+str(h),'all','all',h)
                log('spare','all','all',5,True)
                log('extreme','crash','hot')
                log('extreme60','crash','high60')
if __name__=='__main__':
    try:main(Mix())
    except Exception as exc:
        print('MIX_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
