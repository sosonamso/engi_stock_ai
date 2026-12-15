"""Earlier 2019-21 reversal proxy & trend checks, then causal annual switch replay."""
from regime_mix import Mix,account,difference,emit,main,np,traceback

RULES=['off','all','hot','mid','up','down','high60','low60','mid60']

class History(Mix):
    def prehistory(self,q,raw,m):
        x=q[0][3]
        ranks=np.argsort(np.lexsort((-x[:,44],-raw)))+1
        self.observe(q,{},raw,m,ranks,np.full(len(x),np.nan))
    def observe(self,q,ref,raw,m,ranks,score):
        if q[0][0]>='20220101' and self.rows and self.rows[0][0]<'20220101':
            # Preserve last 2021 close as mark and terminate previous window independently.
            self.past()
            self.rows.clear();self.events.clear();self.setups.clear()
            self.prev={};self.br=None
        super().observe(q,ref,raw,m,ranks,score)
    def past(self):
        for w in ('old','2019','2020','2021'):
            idx=[i for i,v in enumerate(self.rows) if w=='old' or v[0].startswith(w)]
            for tag,opt in [('std',{}),('cost',dict(slip=.0015))]:
                for label,r,v in [('B','off','off'),('deep','marketcrash','off'),('both','marketcrash','all')]+[('V'+k,'off',k) for k in RULES[1:]]:
                    a,y=account(self.rows,idx[0],idx[-1],r,v,**opt)
                    if label=='B':base=y
                    emit('old',w,tag,label,values=a+difference(y,base))
    def finish(self,final):
        self.rows.append((final[0],final[1],[],{}))
        for yr in range(2024,2027):
            ix=[i for i,v in enumerate(self.rows) if str(yr-2)<=v[0]<str(yr)]
            def train(v):
                a,_=account(self.rows,ix[0],ix[-1],'all',v)
                return a[1]+a[2]
            best=max(RULES,key=train)
            print('PICK',yr,best)
            for d,_,_,p in self.rows:
                if d.startswith(str(yr)):p['Vadaptive']=p.get('V'+best,[])
        for w in ['later','2024','2025','2026']:
            ix=[i for i,v in enumerate(self.rows) if (v[0]>='2024' if w=='later' else v[0].startswith(w))]
            for tag,opt in [('std',{}),('cost',dict(slip=.0015))]:
                for label,r,v in [('B','off','off'),('R','all','off'),('V','all','all'),('adaptive','all','adaptive')]:
                    a,y=account(self.rows,ix[0],ix[-1],r,v,**opt)
                    if label=='B':base=y
                    if label=='R':rb=y
                    emit('follow',w,tag,label,values=a+difference(y,base)+difference(y,rb if label!='B' else base))
if __name__=='__main__':
    try:main(History())
    except Exception as exc:
        print('PAST_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
