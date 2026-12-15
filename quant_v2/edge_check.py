"""Aggregate-only B placebo and VCP diagnostics. No account changes."""
import json, traceback, math
from collections import defaultdict
import numpy as np
from rebound import main, portfolio, horizon, emit, blocks, flows, investor_input, s
from korea_trend import Template
from swing_data import industry

def evaluated(rows):
    stat,y=portfolio(rows,0,len(rows)-1)
    return [*stat[:4],stat[7],stat[8],np.sqrt(252)*y.mean()/y.std()],y

def result(rows,tag,window,base=None):
    stat,y=evaluated(rows)
    if base is not None:
        d=100*(np.log1p(base)-np.log1p(y))
        stat.extend([d.mean(),*blocks(d,np.arange(len(d)))[1:]])
    emit('fixed',window,tag,values=stat)
    return y

def exits(q,k):
    op=q[1][1][k][1]
    cost=op*1.0005*1.00015
    peak=op
    sold=0
    out={}
    def net(j,p):
        return 100*(p*.9995*(1-.00015-s.tax(q[j][0]))/cost-1)
    for j in range(1,6):
        p=q[j][1][k]
        peak=max(peak,p[3])
        if j==5:
            for name in ['hold','failed','trail','split']:
                if name not in out:out[name]=net(j,p[2]) if name!='split' or not sold else .5*(net(j,p[2])+sold)
            break
        nn=q[j+1][1][k]
        if nn[3]==nn[4] and nn[2]<.72*p[2]:continue
        if p[2]<q[0][1][k][3] and 'failed' not in out:out['failed']=net(j+1,nn[1])
        if p[2]<=peak*.93 and 'trail' not in out:out['trail']=net(j+1,nn[1])
        if not sold and p[2]>=op*1.07:sold=net(j+1,nn[1])
    return out

class Edge(Template):
    def load(self,store,key):
        super().load(store,key)
        self.flow=flows(store,key,sorted(investor_input.DATES))
        self.books=json.load(open('industries.json'))
        self.vol=[];self.inputs=[];self.obs=defaultdict(list)
        self.names={}
    def labels(self,d,names):self.names[d]=names
    def observe(self,q,ref,raw,m,ranks,score):
        t=len(self.rows)
        super().observe([q[0]],ref,raw,m,ranks,score)
        d,px,keys,x,_=q[0]
        names=self.names.pop(d)
        self.vol.append(np.median(x[:,30]))
        liq=x[:,44];stops=np.clip(2*x[:,32],.04,.12)
        def take(ix):return [(keys[i],float(stops[i])) for i in ix[:10]]
        top=np.argsort(ranks)[:10]
        self.inputs.append((keys,stops,take(top),take(np.argsort(-liq)),take(np.argsort(-x[:,4])),
                     np.array([k[0] for k in keys])*5+np.argsort(np.argsort(liq))*5//len(keys),top))
        v=self.rows[-1][3]['vcp']
        if not v or len(q)<6:return
        y=horizon(q,5)
        snap=max((a for a in self.books if a<=d),default='')
        sec=industry(keys,names,self.books.get(snap,{}),x)
        for k,_ in v:
            i=keys.index(k)
            if not np.isfinite(y[i]):continue
            attrs=['all']
            if np.isfinite(sec[i]):attrs.append('sectorTop' if sec[i]>=.25 else 'sectorRest')
            if t>=60:attrs.append('volatile' if self.vol[-1]>np.median(self.vol[-61:-1]) else 'quiet')
            if t>=5:
                flow=[self.flow.get(self.rows[t-j][0],{}).get(k[1].decode()) for j in range(1,6)]
                if all(flow):
                    f,a=np.sum(flow,axis=0)
                    attrs.append('both' if min(f,a)>0 else 'other')
                    attrs.extend(['foreign' if f>0 else 'noForeign','inst' if a>0 else 'noInst'])
            for label in attrs:self.obs[label].append((t,d,q[5][0],y[i]))
            for label,ret in exits(q,k).items():
                if label=='hold':assert abs(ret-y[i])<1e-7
                self.obs[label].append((t,d,q[5][0],ret-y[i]))
    def finish(self,final):
        self.rows.append((final[0],final[1],[],{}))
        print('DATES',self.rows[0][0],final[0])
        for w,lo,hi in [('pool','2022','2027'),('early','2022','2026'),('recent','2026','2027')]+[(str(i),str(i),str(i+1)) for i in range(2022,2026)]:
            ii=[i for i,r in enumerate(self.rows) if lo<=r[0]<hi]
            rows=[self.rows[i] for i in ii]
            base=result(rows,'B',w)
            for j,key in enumerate(['ungated','liquid','strength'],2):
                alt=[(d,p,self.inputs[i][j] if i<ii[-1] and (j==2 or primary) else [],{}) for i,(d,p,primary,_) in zip(ii,rows)]
                result(alt,key,w,base)
            if not w.isdigit():
                for key,obs in self.obs.items():
                    days=defaultdict(list)
                    for t,d,end,r in obs:
                        if lo<=d and end<hi:days[t].append(r)
                    if not days:continue
                    a=np.array([np.mean(v) for v in days.values()])
                    emit('diagnose',w,key,values=[sum(map(len,days.values())),len(days),np.mean(np.concatenate(list(days.values()))),
                        a.mean(),*blocks(a,np.array(list(days)))[1:]])
            n=500 if w=='pool' else 150
            for matched in [False,True]:
                rng=np.random.default_rng(7342)
                batches=[]
                for i,(d,p,primary,_) in zip(ii,rows):
                    if i==ii[-1] or not primary:
                        batches.append([[]]*n);continue
                    keys,stops,_,_,_,g,top=self.inputs[i]
                    if matched:
                        idx=np.zeros((n,10),int)
                        for group in np.unique(g[top]):
                            cols=np.where(g[top]==group)[0];valid=np.where(g==group)[0]
                            idx[:,cols]=valid[np.argsort(rng.random((n,len(valid))),axis=1)[:,:len(cols)]]
                    else:
                        idx=np.array([rng.choice(len(keys),10,replace=False) for _ in range(n)])
                    opts=[(k,float(stop)) for k,stop in zip(keys,stops)]
                    batches.append([[opts[j] for j in a] for a in idx])
                stats=[];curves=[]
                for j in range(n):
                    a,y=evaluated([(d,p,batches[i][j],{}) for i,(d,p,_,_) in enumerate(rows)])
                    stats.append(a);curves.append(y)
                a=np.array(stats)
                dif=100*(np.log1p(base)-np.log1p(curves).mean(0))
                emit('random',w,'matched' if matched else 'all',values=[n,*np.percentile(a[:,1],[5,50,95]),
                    sum(a[:,0]>=100*(np.prod(1+base)-1)),*np.median(a[:,2:],axis=0),dif.mean(),*blocks(dif,np.arange(len(base)))[1:]])
                del batches
if __name__=='__main__':
    try:main(Edge())
    except Exception as exc:
        print('EDGE_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
