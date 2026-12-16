"""An isolated comparison of price-volume and investor-volume conventions.
Read the earlier sealed inputs. Never overwrite a bundle or a watchlist.
Only aggregate counts, anonymous distributions and gate changes leave the runner.
"""
from collections import Counter
import csv
import io
import json
import numpy as np
import clean
import factors
from ...evaluate import emit
from .clock import LAST
from .deployment import capacity


CUT='20261214'
DAYS=('20261215','20261216')


def investor(payload,day):
    it=csv.reader(io.StringIO(payload.decode('utf8'),newline=''))
    header=next(it)
    assert header[:3]==['ticker','date','acml_vol']
    answer={}
    for code,key,volume,*_ in it:
        if key!=day or code in answer or int(volume)<=0:raise ValueError('flow coverage')
        answer[code]=int(volume)
    return answer


def filtered(payload,known,history,resize):
    """Only the last one or two dates change. An eligible name's valid
    segment covers both dates. Deltas on earlier segments are immaterial."""
    it=csv.reader(io.StringIO(payload.decode('utf8'),newline=''))
    out=io.StringIO(newline='')
    writer=csv.writer(out,lineterminator='\n')
    if next(it)!=clean.COLUMNS:raise ValueError('input columns')
    writer.writerow(clean.COLUMNS)
    stats=Counter(observed=0,missing=0,same=0,greater=0,smaller=0,eligible=0,kept=0,added=0,removed=0)
    ratios=[]
    active=[]
    for r in it:
        if r[13] in clean.COMMON and r[12]=='OK':
            code=r[2]
            value=int(r[8])
            if value<=0:raise ValueError('positive volume expected')
            vol=known.get(code)
            if vol is None:
                stats['missing']+=1
                vol=value
            else:
                stats['observed']+=1
                stats['same' if vol==value else 'greater' if vol>value else 'smaller']+=1
                ratios.append(100.*value/vol)
                if r[-1]=='1':active.append(ratios[-1])
            key=(r[1],code,r[16])
            diff=(vol-value)*int(r[7])
            history[key]+=diff
            if r[-1]=='1':stats['eligible']+=1
            if resize and int(r[23])>=252:
                amount=float(r[24])+history[key]/20.
                flag=str(int(amount>=2.e9))
                if flag!=r[-1]:stats['added' if flag=='1' else 'removed']+=1
                r[-2]=str(amount)
                r[-1]=flag
            if r[-1]=='1':stats['kept']+=1
            r[8],r[22]=str(vol),str(vol/float(r[17]))
        writer.writerow(r)
    for key,z in [('pct',ratios),('activePct',active)]:
        if len(z)>=10:
            stats[key]=np.percentile(z,[5,25,50,75,95]).tolist()
            stats[key+'Below95']=sum(v<95 for v in z)
    return out.getvalue().encode('utf8'),dict(stats)


def aliases(arr,ids):
    return np.array([ids.setdefault((int(m),bytes(t)),len(ids))
                     for m,t in zip(arr['market'],arr['ticker'])])


def restore(store,key,root):
    from .clock import restore as base
    import panel
    import nh_sync
    import feature_store as fs
    base(store,key,root)
    groups=panel.baseline()
    names,fp,plan,done,lineage=fs.partitions(store,groups)
    labels=list(plan)
    stop=labels.index(fs.PREFIX+LAST)
    origin=labels.index(fs.PREFIX+CUT)
    begin=max(i for i in range(origin) if fs.checkpoint(labels,i))
    saved,meta=fs.checked(store,key,labels[begin],lineage[labels[begin]],
                          done[labels[begin-1]] if begin else '')
    modes=('regular','fixed','resize')
    states={name:factors.Window.restore(saved) for name in modes}
    totals={k:Counter() for k in modes}
    del saved
    data={}
    summary=[]
    before=plan[labels[begin]][-1]
    for i in range(begin+1,stop+1):
        label=labels[i]
        arrays,meta=fs.checked(store,key,label,lineage[label],done[labels[i-1]])
        for source,files,st in fs.inputs(store,key,plan[label],names,fp,before,groups):
            for day in st['sessions']:
                payload=files[day+'.csv']
                if day>=CUT:
                    known=investor(store.read(nh_sync.LABEL+day,key)['flow.csv'],day)
                    info=dict(day=day,flow=len(known))
                ids={}
                for name,w in states.items():
                    alt=payload
                    if day>=CUT and name!='regular':
                        if day==CUT:
                            _,q=filtered(payload,known,Counter(),False)
                            info['overlap']=q
                        else:
                            alt,q=filtered(payload,known,totals[name],name=='resize')
                            info[name]=q
                    a,_,_=w.push(day,alt)
                    if name=='regular':
                        assert fs.same_result(arrays[day+'.npy'],factors.dump(a))
                    if day>=CUT:
                        assert np.isfinite(a['values']).all()
                        data[day+name]=a['values'].copy()
                        data[day+name+'ids']=aliases(a,ids)
                if day>=CUT:summary.append(info)
            before=source
    assert [v['day'] for v in summary]==[CUT,*DAYS]
    np.savez(root/'versions.npz',**data)
    (root/'checks.json').write_text(json.dumps(summary,allow_nan=False))


def rank(x,coef):
    import b_web
    score=b_web.design(x)@coef
    order=np.lexsort((-x[:,44],-score))
    gate=int((x[:,20]>0).sum()*2>=len(x))
    return score,order,gate


def measure(x,u,y,v,coef):
    score,a,gate=rank(x,coef)
    other,b,alternate=rank(y,coef)
    ids=u[a[:10]];alts=v[b[:10]]
    def caps(z,j,n):
        hot=j[np.argsort(z[j,32],kind='stable')[-2:]]
        w=np.where(np.isin(j,hot),5.e6,1.e7)
        thick=np.expm1(z[j,44])*capacity(5)>=w
        return set(n[hot]),set(n[j[thick]])
    sa,da=caps(x,a[:10],u);sb,db=caps(y,b[:10],v)
    both=set(ids)&set(alts)
    _,i,j=np.intersect1d(u,v,return_indices=True)
    delta=100*np.abs(np.expm1(y[j,44])/np.expm1(x[i,44])-1.)
    order=np.argsort(a)
    new=np.argsort(b)
    distance=np.abs(order[i]-new[j])
    ranks=np.corrcoef(order[i],new[j])[0,1]
    size=len(i)
    assert size>=10
    return dict(base=len(x),size=len(y),common=size,gate=gate,alternate=alternate,
                retained=len(both),sameRank=(ids==alts).sum(),top3=len(set(ids[:3])&set(alts[:3])),
                switched=len((da^db)&both),riskChange=len((sa^sb)&both),
                pctMove=np.percentile(distance,[50,90,95,99]),rankCorr=ranks,
                shift10=(distance>=10).sum(),amountPct=np.percentile(delta,[50,95,99]),
                relative=np.percentile(100*y[j,40]/x[i,40],[5,50,95]),
                rerank=np.abs(x[i,:40]-y[j,:40]).max(axis=0).round(10).astype(bool).sum(),
                beyond=(distance>=50).sum())


def study(db):
    assert db.dates[-1]==LAST
    db.train_b(first=2026)
    coef=db.coefficients[2026,'B']
    summary=json.loads((db.root/'checks.json').read_text())
    rows=json.loads((db.root/'aligned.json').read_text())['anchors']
    with np.load(db.root/'versions.npz',allow_pickle=False) as data:
        for info in summary:
            day=info.pop('day')
            t=db.dates.index(day)
            x=data[day+'regular'];ids=data[day+'regularids']
            np.testing.assert_allclose(x,db.x[db.sl(t)],atol=1.e-12,rtol=1.e-10)
            score,order,gate=rank(x,coef)
            check=next(r for r in rows if r['date']==day)
            assert order[:10].tolist()==check['offset'] and gate==int(check['allow'])
            emit('rsVolume',day=day,**info)
            for name in ('fixed','resize'):
                v=data[day+name];alt=data[day+name+'ids']
                stats=measure(x,ids,v,alt,coef)
                if name=='fixed':
                    assert np.array_equal(ids,alt)
                    np.testing.assert_allclose(x[:,:40],v[:,:40],atol=1.e-10,rtol=1.e-10)
                if day==CUT:assert stats['retained']==stats['sameRank']==10
                emit('rsVolumeRank',day=day,mode=name,**stats)
