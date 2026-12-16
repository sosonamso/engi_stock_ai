"""Past-only replacement queues for the B selection challenge."""
from types import SimpleNamespace
import numpy as np
from ...diagnostics import ranks
from ..observations import extra

FIELDS=[32,44,1,2,12]
CONTROLS=('B','second','third','turnover','risk','path','sector','all50')


def distances(x,selected,full=True):
    if not np.isfinite(x).all():raise ValueError('missing input')
    groups=range(x.shape[1]) if full else FIELDS
    z=np.column_stack([ranks(x[:,j]) for j in groups])/len(x)
    focus=z[:,FIELDS] if full else z
    delta=np.square(focus[selected,None]-focus[None])
    out=dict(risk=delta[:,:,:2].sum(axis=2),path=delta.sum(axis=2))
    if full:
        out['all50']=np.stack([np.sum((z[i]-z)**2,axis=1) for i in selected])
    return focus,out


def match(order,remaining,board,sector,dist,key):
    source=dist['path' if key=='sector' else key]
    available=np.zeros(len(board),bool)
    available[remaining]=True
    chosen=[]
    for k,i in enumerate(order):
        pool=available&(board==board[i])
        if not pool.any():pool=available.copy()
        if key=='sector' and sector[i]>=0:
            narrow=pool&(board==board[i])&(sector[i]==sector)
            if narrow.any():pool=narrow
        j=np.argmin(np.where(pool,source[k],np.inf))
        assert pool[j]
        chosen.append(j)
        available[j]=False
    return np.asarray(chosen)


def balance(z,board,sector,order,other):
    industry=(sector[order]>=0)
    m=(board[order]==board[other])
    hits=industry&m&(sector[order]==sector[other])
    hit=np.mean(np.abs(z[order]-z[other]),axis=0)
    return np.r_[m.sum(),industry.sum(),hits.sum(),hit*len(order)]


def day(db,t,row,board,sector,full=True):
    sl=db.sl(t)
    x=db.x[sl]
    y,g=board[sl],sector[sl]
    chosen=np.asarray(row)-sl.start
    order=np.lexsort((-x[:,44],-db.base[sl]))
    assert np.array_equal(chosen,order[:10]) and len(order)>=30
    outside=order[10:]
    z,dist=distances(x,chosen,full)
    queues=dict(B=chosen,second=order[10:20],third=order[20:30],
        turnover=outside[np.lexsort((outside,-x[outside,44]))[:10]])
    for key in (('risk','path','sector','all50') if full else ('risk','path')):
        queues[key]=match(chosen,outside,y,g,dist,key)
    diag={}
    for key,ix in queues.items():
        assert len(np.unique(ix))==10
        if key!='B':assert not set(ix)&set(chosen)
        diag[key]=balance(z,y,g,chosen,ix)
    return SimpleNamespace(a=sl.start,chosen=chosen,outside=outside,z=z,score=dist,
        exchange=y,group=g,queues=queues,balance=diag)


def legacy(d,order,old,market,previous,dist):
    """Keep a substitute for consecutive B days when both names still qualify."""
    used=set()
    options={d[j]:j for j in old}
    take=np.full(len(order),-1,int)
    repeated=0
    for k,i in enumerate(order):
        sid=d[i]
        if sid in previous:
            repeated+=1
            j=options.get(previous[sid])
            if j is not None and market[j]==market[i] and j not in used:
                take[k]=j
                used.add(j)
    retained=len(used)
    valid=np.zeros(len(d),bool)
    valid[old]=True
    if used:valid[list(used)]=False
    for k in np.flatnonzero(take<0):
        members=valid&(market==market[order[k]])
        if not members.any():members=valid.copy()
        j=np.argmin(np.where(members,dist[k],np.inf))
        assert members[j]
        take[k]=j
        valid[j]=False
    return take,dict(zip(d[order],d[take])),repeated,retained


def rotations(db,top,sector=None):
    board=extra(db)[db.lut[db.t,db.sid],1]
    if sector is None:
        sector=np.memmap(db.root/'peers',dtype='f8',mode='r').reshape(-1,3)[:,0]
    assert len(sector)==db.n and np.isin(board,[0,1]).all()
    keys=(*CONTROLS,'sticky')
    queues={k:[[] for _ in top] for k in keys}
    b={k:np.zeros((db.days,3+len(FIELDS))) for k in keys}
    used={k:np.zeros(db.days) for k in keys}
    memory={}
    prior={k:set() for k in keys}
    counts=np.zeros((db.days,2))
    for t,row in enumerate(top):
        if not len(row):continue
        d=day(db,t,row,board,sector)
        s=db.sl(t)
        ids=db.sid[s]
        new,memory,same,kept=legacy(ids,d.chosen,d.outside,d.exchange,memory,d.score['path'])
        counts[t]=same,kept
        d.queues['sticky']=new
        d.balance['sticky']=balance(d.z,d.exchange,d.group,d.chosen,new)
        for k,u in d.queues.items():
            balance_row=d.balance[k]
            queues[k][t]=(u+s.start).tolist()
            b[k][t]=balance_row
            now=set(ids[u])
            assert len(now)==10
            used[k][t]=len(now&prior[k])
            prior[k]=now
    return SimpleNamespace(queues=queues,balance=b,used=used,counts=counts)
