"""Extension to earlier years, explicit sale tests and rolling selection."""
from allocation_lab import Lab,main,END,COMBOS,PLANS,replay,difference,emit,np,traceback
from mix_history import History

class Check(Lab):
    prehistory=History.prehistory
    def observe(self,q,ref,raw,m,ranks,score):
        if q[0][0]>END:return
        if q[0][0]>='20220101' and self.rows and self.rows[0][0]<'20220101':
            self.evaluate(self.rows,'prior',['B','V'])
            self.rows.clear();self.events.clear();self.setups.clear()
            self.prev={};self.br=None
        super().observe(q,ref,raw,m,ranks,score)
        self.rows[-1][3]['rank']=dict(zip(q[0][2],ranks.tolist()))
    def evaluate(self,rows,period,combos):
        print('WINDOW',period,rows[0][0],rows[-1][0])
        for c in combos:
            a,b=replay(rows,'10',c)
            for key in PLANS+(['rolling'] if period=='later' else []):
                a,y=replay(rows,key,c)
                emit('check',period,key,c,values=a+difference(y,b))
                if period not in ('prior','later') and key in ['count','tight','scale6','scale7','scale8','scale10','both','gentle','reverse','10']:
                    for mode in ('active','protect'):
                        if key=='10' and mode=='active':continue
                        z,ret=replay(rows,key,c,trim=mode)
                        emit('trim',period,mode,key,c,values=z+difference(ret,y))
    def finish(self,final):
        if self.rows[-1][0]<END:self.rows.append((final[0],final[1],[],{}))
        assert self.rows[-1][0]==END
        self.evaluate(self.rows,'pool',COMBOS)
        for year in range(2024,2027):
            hist=[r for r in self.rows if str(year-2)<=r[0]<str(year)]
            def score(k):
                a,_=replay(hist,k,'B')
                return a[1]+a[2]
            choice=max(PLANS,key=score)
            print('CHOSEN',year,choice)
            for d,_,_,p in self.rows:
                if d.startswith(str(year)):p['choice']=choice
        self.evaluate([r for r in self.rows if r[0]>='2024'],'later',COMBOS)

if __name__=='__main__':
    try:main(Check())
    except Exception as exc:
        print('CHECK_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
