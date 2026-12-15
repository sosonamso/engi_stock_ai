"""Post-hoc sensitivity only. Matched candidates, leave-one-signal-day-out and pre-2022 replication."""
from mix_history import History,main,np,traceback,account,difference,emit
from regime_mix import Mix

class Stress(History):
    def observe(self,q,ref,raw,m,ranks,score):
        if q[0][0]>='20220101' and self.rows and self.rows[0][0]<'20220101':
            self.measure('old')
            self.rows.clear();self.events.clear();self.setups.clear()
            self.prev={};self.br=None
        prev=self.br
        Mix.observe(self,q,ref,raw,m,ranks,score)
        d,px,top,p=self.rows[-1]
        if prev is None or self.br>prev:return
        for threshold in [60,65,68,70,72,75,80]:
            if 100*self.br+1e-9>=threshold:p['V'+str(threshold)]=p.get('Vall',[])
        v=p.get('V70',[])
        if v:
            assert v==p['Vhotdown']
            p['Vsame']=top[:len(v)]
            p['Vpop']=[item for item in p['break'] if item[0] not in {k for k,_ in v}][:len(v)]
        if self.br<.5:
            for threshold in [15,18,20,22,25,30]:
                if self.br*100<threshold:p['R'+str(threshold)]=p.get('Rall',[])
    def measure(self,w):
        rows=self.rows
        r='off' if w=='old' else 'all'
        def run(v='off',h=5,rb=r):
            return account(rows,0,len(rows)-1,rb,v,h)
        _,base=run()
        for v in 'off 60 65 68 70 72 75 80 same pop'.split():
            for h in ([3,4,5,6,7,10,20] if v=='70' else [5]):
                a,y=run(v,h)
                emit('probe',w,v,h,values=a+difference(y,base))
        for h in [15,18,20,22,25]:
            a,y=run('all',h)
            emit('probe',w,'all',h,values=a+difference(y,base))
        if w!='old':
            for t in [15,18,20,22,25,30]:
                a,y=run(rb=str(t))
                emit('probe',w,'R'+str(t),1,values=a+difference(y,base))
        for v in ['70','R']:
            if v=='R' and w=='old':continue
            def sim():
                return run() if v=='R' else run(v)
            field='Rall' if v=='R' else 'V70'
            pool=[]
            full=sim()[0][1]
            for _,_,primary,p in rows[:-1]:
                if not p.get(field):continue
                old=p.pop(field)
                pool.append(sim()[0][1])
                p[field]=old
            if pool:emit('loo',w,v,values=[len(pool),full,min(pool),np.median(pool),max(pool),sum(abs(x-full)>.00001 for x in pool)])
    def finish(self,final):
        self.rows.append((final[0],final[1],[],{}))
        hold=self.rows
        for w,lo,hi in [('pool','2022','2027'),('early','2022','2026'),('recent','2026','2027')]:
            self.rows=[a for a in hold if lo<=a[0]<hi]
            self.measure(w)
if __name__=='__main__':
    try:main(Stress())
    except Exception as exc:
        print('STRESS_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
