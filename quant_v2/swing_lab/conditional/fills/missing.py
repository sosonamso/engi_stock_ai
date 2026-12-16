"""Anonymous same-day controls for B signal clusters with no cohort score."""
from collections import defaultdict
import numpy as np
from ...data import SEG,C,O,H,L,RAW,FEE,HOLD
from ...evaluate import emit
from ...rebuild.validation import circular_sum
from ...diagnostics import ranks
from ..observations import extra
from ..opportunity import labels
from ..ledger import Order
from .hold_points import historical,QUANTILES


def cohort_reason(db,mon):
    """0 sufficient, 1 observations, 2 dates, 3 both, -1 before test."""
    b=[]
    diagnosis=np.full(db.n,-1,np.int8)
    for t in range(db.days-HOLD):
        if db.year[t]<2019 or db.year[t+HOLD]>=2026:continue
        k=db.sl(t)
        good=np.isfinite(historical(db,t))
        b.append((db.year[t+HOLD],mon.regime[t],db.base[k],good))
    for year in range(2022,2027):
        rows=[q for q in b if q[0]<year]
        edge=np.quantile(np.concatenate([r[2] for r in rows]),QUANTILES)
        days=np.zeros(66,int)
        counts=np.zeros(66,int)
        for _,m,x,ok in rows:
            v=np.bincount(m*11+np.searchsorted(edge,x[ok]),minlength=66)
            days+=v>0
            counts+=v
        label=(counts<100).astype(np.int8)+2*(days<40)
        for t in np.flatnonzero(db.year==year):
            sl=db.sl(t)
            reason=label[11*mon.regime[t]+mon.bucket[sl]]
            assert np.array_equal(mon.points[sl]<0,reason>0)
            diagnosis[sl]=reason
    return diagnosis


def evaluate_all(db,t,terms):
    """One-share opening outcome for every eligible issuer at T.
    Same rules as Lot, including blocked holding-day 20 and late exits.
    """
    ix=db.sl(t)
    k=db.sid[ix]
    dates=np.arange(t+1,t+1+HOLD)
    assert dates[-1]<db.days
    prev=db.tape[db.lut[t,k]]
    path=db.tape[db.lut[dates[:,None],k[None,:]]]
    first=path[0]
    entry=first[:,O]
    factor=prev[:,RAW]/prev[:,O]
    other=first[:,RAW]/np.maximum(entry,1.e-20)
    lim=prev[:,C]*(1+terms.ceiling)
    fill=(first[:,SEG]==prev[:,SEG])&(entry>0)&(entry<=lim)&(entry<prev[:,C]*1.28)
    fill&=(first[:,RAW]<=lim*prev[:,RAW]/prev[:,O])&(np.abs(factor-other)<=1.e-6*np.maximum(factor,other))
    cost=terms.costs
    alive=fill.copy()
    forced=np.zeros(len(k),bool)
    mark=np.ones(len(k))
    result=np.zeros(len(k))
    start=np.where(fill,entry,1.)
    stop=1-db.stops[ix]
    extended=np.zeros_like(alive)
    broken=np.zeros_like(alive)
    j=0
    while alive.any():
        d=t+j+1
        assert d<db.days
        bar=path[j] if j<HOLD else db.tape[db.lut[d,k]]
        broken|=alive&(bar[:,SEG]!=prev[:,SEG])
        if j+1>=HOLD:
            cut=alive&broken
            result[cut]=mark[cut]*(1-cost.cut)*(1-db.tax[d]-FEE-cost.slip)
            alive&=~cut
        op,cl,hi,lo=bar[:,O:L+1].T/start
        locked=(hi==lo)&(hi<.72*mark)&(d<db.days-1)
        valid=alive&~broken
        tgt=np.maximum(op,hi/(1+cost.through))>=1.15-1.e-10
        act=valid&~locked
        sale=act&(forced|tgt|(j+1>=HOLD))
        price=np.where(forced,op,np.where(tgt,np.maximum(op,1.15),cl))
        result[sale]=price[sale]*(1-db.tax[d]-FEE)*(1-cost.slip)
        alive&=~sale
        forced|=act&(cl<=stop+1.e-10)
        mark[valid]=cl[valid]
        if j+1==HOLD:extended|=alive
        j+=1
    gain=np.where(fill,result/((1+cost.slip)*(1+FEE))-1,0.)
    assert np.isfinite(gain).all()
    return fill,gain,extended


def groups(v):
    return np.minimum(4,(ranks(v)*5/len(v)).astype(int))


def peers(db,t,chosen,other):
    """Three non-B peers in the same board and two risk/liquidity bins.
    Fallback labels are explicit and strict matches are also tested alone.
    """
    sl=db.sl(t)
    board=extra(db)[db.lut[t,db.sid[sl]],1]
    atr=groups(db.x[sl,32])
    liquidity=groups(db.x[sl,44])
    for j in chosen:
        same=board[other]==board[j]
        risk=atr[other]==atr[j]
        size=liquidity[other]==liquidity[j]
        for z,x in enumerate((same&risk&size,same&risk,same,np.ones(len(other),bool))):
            pool=other[x]
            if len(pool)>=3:break
        assert len(pool)>=3
        yield z,pool


def audit(db,a,ix,net,ok,extended):
    u=labels(db,a.opening,a.ix)
    accepted=u.ix[u.mature]
    lookup={i:j for j,i in enumerate(ix)}
    where=np.array([lookup[i] for i in accepted])
    np.testing.assert_array_equal(ok[where],u.fill[u.mature])
    v=u.gain[u.mature]
    y=net[where]/100
    # The old offer estimate marks day-20 locks down immediately.
    # It is also allowed to differ at the terminal day itself.
    problem=np.abs(v-y)>1.e-8
    possible=extended[where]|(db.t[accepted]+HOLD==db.days-1)
    assert not np.any(problem&~possible)
    for i in np.flatnonzero(possible):
        j=accepted[i]
        day=db.t[j]+1
        lot=Order(a.opening,j,j,1,0.,day).activate(db,day)
        if lot is None:
            assert not ok[where[i]]
            continue
        for d in range(day,db.days):
            sale=lot.update(d,d==db.days-1)
            if sale:break
        assert abs(sale.pnl-y[i])<1.e-9
    emit('rsMSAudit',offers=len(v),n=u.fill[u.mature].sum(),extra=extended[where].sum(),
          mismatch=problem.sum(),unexpected=(problem&~possible).sum(),earlier=v.mean()*100,
          waiting=y.mean()*100,unchanged=(~problem).sum())


def daily(db,mon,a):
    frames=[]
    reasons=cohort_reason(db,mon)
    for t in np.flatnonzero((db.year>=2016)&(np.arange(db.days)+HOLD<db.days)):
        sl=db.sl(t)
        order=np.argsort(mon.rank[sl])
        top=order[:10]
        other=order[10:]
        assert np.all(mon.rank[sl][top]==np.arange(1,11))
        fill,gain,extended=evaluate_all(db,t,a.terms)
        market=gain[other].mean()
        next10=gain[other[:10]].mean()
        for j,(kind,siblings) in zip(top,peers(db,t,top,other),strict=True):
            i=j+sl.start
            frames.append((i,t,db.sid[i],mon.rank[i],mon.regime[t],reasons[i],mon.points[i],
                    fill[j],gain[j]*100,market*100,next10*100,gain[siblings].mean()*100,kind,extended[j]))
    fields='ix t stock rank state reason points fill net market next10 peer backoff extra'.split()
    table={k:col.astype(bool if k in ('fill','extra') else float if k in ('net','market','next10','peer') else int)
           for k,col in zip(fields,np.asarray(frames).T,strict=True)}
    audit(db,a,table['ix'],table['net'],table['fill'],table['extra'])
    return table


def clusters(ts):
    u=np.unique(ts)
    if not len(u):return {}
    start=np.r_[True,np.diff(u)>HOLD]
    return dict(zip(u,np.cumsum(start)))


def early(o,mask):
    dates=np.unique(o['t'][mask])
    if not len(dates):return mask
    return mask&np.isin(o['t'],dates[np.r_[True,np.diff(dates)>HOLD]])


def moments(o,mask,span,ci=False):
    t,y,z,peer,matched,ok=[o[k][mask] for k in ('t','net','market','peer','backoff','fill')]
    groups=clusters(t)
    item=dict(dates=len(groups),episodes=len(set(groups.values())),offers=len(t),n=ok.sum(),
              exact=(matched==0).sum(),names=len(set(o['stock'][mask])))
    if len(t)<10 or ok.sum()<10:return item
    p=y-peer
    item.update(per=y.mean(),win=100*(y[ok]>0).mean(),avg=y[ok].mean(),market=z.mean(),next10=o['next10'][mask].mean(),
          matched=peer.mean(),diff=p.mean(),relative=(y-z).mean(),direct=(y-o['next10'][mask]).mean(),
          mid=np.median(y[ok]),medianDelta=np.median(p),success=100*(p>0).mean())
    cols=np.zeros((span[1]-span[0]+1,5))
    np.add.at(cols,t-span[0],np.column_stack((np.ones(len(t)),y,z,peer,p)))
    q=cols[:,0]>0
    means=cols[q,1:]/cols[q,:1]
    item.update(dateValue=means[:,0].mean(),dateSpread=means[:,3].mean())
    if len(groups)>=3:
        ids=np.array([groups[k] for k in sorted(groups)])
        sums=cols[q]
        n=np.bincount(ids)[1:]
        item.update(longest=max(n),maxShare=100*n.max()/n.sum())
        if min(np.unique(ids,return_counts=True)[1])>0 and max(ids)>1:
            l=np.stack([sums[ids!=j].sum(0) for j in np.unique(ids)])
            if np.all(l[:,0]>=10):
                item['withoutOne']=[min(l[:,1]/l[:,0]),max(l[:,1]/l[:,0])]
                item['withoutSpread']=[min(l[:,-1]/l[:,0]),max(l[:,-1]/l[:,0])]
        # Observed start-to-last schedule. Placebo rolls membership
        # inside the allowed calendar; see rotate().
    if ci and len(groups)>=10:
        for b in (20,60):
            boot=circular_sum(cols,b,4000,129853+b)
            valid=boot[:,0]>0
            item['support'+str(b)]=100*valid.mean()
            if valid.mean()>=.95:
                estimates=boot[valid,1:]/boot[valid,:1]
                item['ci'+str(b)]=np.percentile(estimates[:,3],[2.5,97.5])
                item['level'+str(b)]=np.percentile(estimates[:,0],[2.5,97.5])
    return item


def rotate(db,o,span,mask,mode):
    t=o['t']
    clock=np.unique(t[(t>=span[0])&(t+HOLD<=span[1])&(o['state']>=3)])
    dates=np.unique(t[mask])
    if len(dates)<3:return
    select=np.isin(clock,dates)
    # Use full B Top 10 for each date, including partial-missing days.
    ix=np.searchsorted(t,clock)
    assert np.array_equal(t[ix],clock)
    daily=np.column_stack((o['net'],o['market'],o['net']-o['peer'])).reshape(-1,10,3).mean(1)[ix//10]
    rng=np.random.default_rng(130245)
    yr=db.year[clock]
    periods=[np.flatnonzero(yr==year) for year in np.unique(yr)]
    out=[]
    for _ in range(2000):
        cell=np.zeros(len(clock),bool)
        for part in periods:
            if select[part].any():cell[part]=np.roll(select[part],rng.integers(len(part)))
        assert cell.sum()==len(dates)
        out.append(daily[cell].mean(0))
    reference=daily[select].mean(0)
    rate=100*(np.asarray(out)>=reference-1.e-9).mean(0)
    return dict(mode=mode,n=2000,dates=len(dates),pool=len(clock),real=reference,atLeast=rate,
                reference=np.percentile(out,[2.5,50,97.5],axis=0))


def tomorrow(db,o,keep):
    t=o['t'][keep]
    k=o['stock'][keep]
    dates=len(np.unique(t))
    cur,nxt=db.tape[db.lut[t,k]],db.tape[db.lut[t+1,k]]
    yes=(cur[:,SEG]==nxt[:,SEG])&(nxt[:,O]>0)&(cur[:,C]>0)
    out=dict(offers=len(t),dates=dates,n=yes.sum())
    if yes.sum()<10:return out
    c,op,cl=cur[yes,C],nxt[yes,O],nxt[yes,C]
    cc=(cl/c-1)*100
    oc=(cl/op-1)*100
    q=op/c
    out.update(gap=100*(q-1).mean(),cc=cc.mean(),oc=oc.mean(),ccUp=100*(cc>0).mean(),ocUp=100*(oc>0).mean(),
        cc8=100*(cc>=8-1.e-7).mean(),oc8=100*(oc>=8-1.e-7).mean(),
        net=100*((cl/op)*(1-.001)*(1-FEE-db.tax[t[yes]+1])/((1+.001)*(1+FEE))-1).mean())
    return out
