"""Secondary exploratory study after looking at edge_check. Do not promote automatically."""
import numpy as np
from regime_mix import Mix,account,difference,emit,main,traceback
from rebound import flows,investor_input,blocks
from edge_check import evaluated,result

class Follow(Mix):
    def load(self,store,key):
        super().load(store,key)
        self.flow=flows(store,key,sorted(investor_input.DATES))
        self.saved=[];self.vol=[];self.pairs=[]
    def observe(self,q,ref,raw,m,ranks,score):
        t=len(self.rows)
        super().observe([q[0]],ref,raw,m,ranks,score)
        d,px,keys,x,_=q[0]
        _,_,primary,p=self.rows[-1]
        self.vol.append(np.median(x[:,30]))
        vol=t>=60 and self.vol[-1]>np.median(self.vol[-61:-1])
        if primary and t>=5:
            snapshot=[self.flow.get(self.rows[t-j][0],{}) for j in range(1,6)]
            for k,stop in p.get('Vall',[]):
                seq=[a.get(k[1].decode()) for a in snapshot]
                if vol:p.setdefault('Vvolatile',[]).append((k,stop))
                if not all(seq):continue
                both=min(np.sum(seq,axis=0))>0
                tags=['valid','both' if both else 'other']
                if both and vol:tags.append('joint')
                if both and p.get('Vhotdown'):tags.append('bothHot')
                if both and self.br>=.7:tags.append('both70')
                if both and self.br<.7:tags.append('bothMid')
                for key in tags:p.setdefault('V'+key,[]).append((k,stop))
            p['Vplacebo']=primary[:len(p.get('Vboth',[]))]
            if p.get('Vboth') and p.get('Vother') and len(q)>=6:
                from rebound import horizon
                y=horizon(q,5);ids={k:i for i,k in enumerate(keys)}
                def avg(g):return np.nanmean([y[ids[k]] for k,_ in p[g]])
                diff=avg('Vboth')-avg('Vother')
                if np.isfinite(diff):self.pairs.append((t,d,q[5][0],diff))
        if not primary:self.saved.append(None);return
        opts=list(zip(keys,np.clip(2*x[:,32],.04,.12).tolist()))
        # Preserve market, turnover, trailing 20-day return and volatility cells without replacement.
        g=np.array([k[0] for k in keys])
        for col in (44,2,30):g=g*3+np.argsort(np.argsort(x[:,col],kind='stable'))*3//len(keys)
        self.saved.append((opts,g,np.argsort(ranks)))
    def finish(self,final):
        self.rows.append((final[0],final[1],[],{}));self.saved.append(None)
        for w,lo,hi in [('pool','2022','2027'),('early','2022','2026'),('recent','2026','2027')]+[(str(i),str(i),str(i+1)) for i in range(2022,2026)]:
            ix=[i for i,r in enumerate(self.rows) if lo<=r[0]<hi]
            rows=self.rows[ix[0]:ix[-1]+1]
            pair=[(t,v) for t,d,end,v in self.pairs if lo<=d and end<hi]
            if pair:
                t,y=map(np.array,zip(*pair))
                emit('pairs',w,'joint',values=[len(y),y.mean(),*blocks(y,t)[1:]])
            base=result(rows,'B',w)
            for j in (10,20,40):
                controls=[]
                for i in ix:
                    d,p,_,_=self.rows[i];saved=self.saved[i]
                    controls.append((d,p,[saved[0][k] for k in saved[2][j:j+10]] if saved else [],{}))
                result(controls,'rank'+str(j+1),w,base)
            for tag,opt in [('normal',{}),('cost',dict(slip=.0015)),('one',dict(slots=1)),('cap',dict(limit=1.03))]:
                if opt and w.isdigit():continue
                for v in ['off','all','valid','both','other','volatile','joint','bothHot','both70','bothMid','placebo','hotdown']:
                    a,y=account(rows,0,len(rows)-1,'all',v,**opt)
                    if v=='off':rb=y
                    emit('overlay',w,tag,v,values=a+difference(y,rb))
            if w.isdigit():continue
            n=300
            rng=np.random.default_rng(82137)
            draws=[]
            for i in ix:
                saved=self.saved[i]
                if not saved:draws.append([[]]*n);continue
                opts,g,order=saved;top=order[:10]
                ids=np.zeros((n,10),int)
                for group in np.unique(g[top]):
                    cols=np.where(g[top]==group)[0];valid=np.where(g==group)[0]
                    ids[:,cols]=valid[np.argsort(rng.random((n,len(valid))),axis=1)[:,:len(cols)]]
                draws.append([[opts[j] for j in a] for a in ids])
            stats=[];curves=[]
            for j in range(n):
                a,y=evaluated([(d,p,draws[i][j],{}) for i,(d,p,_,_) in enumerate(rows)])
                stats.append(a);curves.append(y)
            a=np.array(stats)
            dif=100*(np.log1p(base)-np.log1p(curves).mean(0))
            emit('random',w,'risk',values=[n,*np.percentile(a[:,1],[5,50,95]),sum(a[:,0]>=100*(np.prod(1+base)-1)),
                *np.median(a[:,2:],axis=0),dif.mean(),*blocks(dif,np.arange(len(base)))[1:]])
if __name__=='__main__':
    try:main(Follow())
    except Exception as exc:
        print('FOLLOW_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
