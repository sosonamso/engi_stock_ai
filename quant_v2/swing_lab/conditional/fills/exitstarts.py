"""Alternative cash starts, all closing charges retained."""
from dataclasses import replace
import numpy as np
from ...evaluate import emit
from ...shortlist import prepare
from ..statistics import period
from .deployment import restart_days
from .execution import plan,recovery_arms
from .hold_trials import tables
from .exit_path import four,logs,levels,result,EFFECTS

WIDTHS=(252,756)

def slices(db,span,width,model):
    a,b=span
    if model=='year':
        for year in range(int(db.dates[a][:4]),int(db.dates[b][:4])):
            left,right=period(db,(str(year)+'0101',str(year)+'1231'))
            if a<=left<right<=b:yield left,right
        return
    if width<1:raise ValueError('duration')
    if model=='monthly':days=restart_days(db,a,b)
    elif model=='separate':days=range(a,b,width)
    else:raise ValueError('method')
    for t in days:
        if t+width>b:break
        yield t,t+width


def summarize(arr):
    q=np.asarray(arr)
    if q.ndim!=3 or q.shape[1:]!=(2,4):raise ValueError('four cash books required')
    values=result(q)
    for j,k in enumerate(EFFECTS):
        g,d=values[:,:,j].T
        win=g>1.e-7
        safe=d>1.e-7
        yield dict(mode=k,n=len(g),better=win.sum(),tie=(np.abs(g)<=1.e-7).sum(),
            milder=safe.sum(),neutral=(np.abs(d)<=1.e-7).sum(),both=(win&safe).sum(),
            growth=np.percentile(g,[10,25,50,75,90]),draw=np.percentile(d,[10,25,50,75,90]),
            average=g.mean(),averageDD=d.mean())


def windows(db,src,arm,span,m,model,width):
    observations=[]
    for t,b in slices(db,span,width,model):
        books=four(db,src,arm,(t,b),mins=m)
        x=logs(books)
        y=levels(x,books[0].length)
        for u,r in zip(y[0],books):
            assert abs(u-r.metrics()['cagr'])<.00001
        observations.append(y)
        if model=='year':
            emit('rsStartYear',minute=m,year=int(db.dates[t][:4]),days=b-t,
                growth=y[0],draw=y[1],change=result(y)[0],milder=result(y)[1])
    for x in summarize(observations):
        emit('rsStartRange',minute=m,model=model,width=width,**x)


def study(db):
    span=period(db,'all')
    src=tables(plan(db,prepare(db),'regular'))['B']
    arm=replace(recovery_arms(db)['regular'],daily=2)
    for m in (0,5):
        windows(db,src,arm,span,m,'year',0)
        for width in WIDTHS:
            for k in ('separate','monthly'):windows(db,src,arm,span,m,k,width)
