"""Fixed-horizon and cross-day robustness of the minute order hypotheses."""
import numpy as np
from ...data import SEG,C
from ...evaluate import emit
from .panelstats import table
from .micro import net


def mark(db,c,horizon):
    day=db.t[c.ix]+1
    last=day+horizon-1
    if last>=db.days:return None
    k=c.issuer
    previous=db.tape[db.lut[day-1,k],SEG]
    v=1.
    for t in range(day,last+1):
        q=db.tape[db.lut[t,k]]
        if q[SEG]!=previous:return (.7*v,True)
        v=q[C]*c.d.o[0]/db.tape[db.lut[day,k],1]
    return (v,False)


def dated(values,days):
    z=np.array(values)
    dates,idx=np.unique(days,return_inverse=True)
    total=np.bincount(idx,weights=z)
    count=np.bincount(idx)
    info=dict(dates=len(dates),dateEV=np.mean(total/count),positive=(total>0).sum())
    if len(dates)>=3:
        less=(z.sum()-total)/(len(z)-count)
        info.update(noDay=[less.min(),less.max()])
    return info


def follow(db,cases,groups):
    if not cases:return
    records=table(cases,extra=False)
    keys=['B','proof','touch','first','main','confirm','confirm3','cross','slow','guard',
          'noLimit','thin','one','long']
    for h in (1,2,3,5,10,20):
        sell=[mark(db,c,h) for c in cases]
        for g in groups:
            pos=[i for i,c in enumerate(cases) if g in c.flags and sell[i] is not None]
            if not pos:continue
            reference={}
            days=[cases[i].d.key for i in pos]
            for k in keys:
                obs=records[k]
                ret=np.array([net(obs[i]['paid'],sell[i][0]) for i in pos])
                if h==1:np.testing.assert_allclose(ret,[obs[j]['net'] for j in pos],atol=1.e-6)
                yes=np.array([obs[i]['yes'] for i in pos])
                amount=ret*np.array([obs[i]['cash']/obs[i]['wanted'] for i in pos])
                r=ret*np.array([obs[i]['portion'] for i in pos])
                reference[k]=r
                info=dict(group=g,mode=k,hold=h,n=len(r),fills=yes.sum(),broken=sum(sell[i][1] for i in pos))
                if yes.sum()>=10:
                    x=ret[yes]
                    info.update(avg=x.mean(),win=100*(x>0).mean(),ev=r.mean(),cash=amount.mean(),
                        worst=x.min(),vsB=np.mean(r-reference['B']),**dated(r,days))
                    if 'main' in reference:
                        info.update(vsMain=np.mean(r-reference['main']),paired=dated(r-reference['main'],days))
                emit('rsVenuePath',**info)
