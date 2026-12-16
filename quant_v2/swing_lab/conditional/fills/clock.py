"""Audit entries against the encrypted dashboard book and a fixed price sample.

Read the existing record only. The later bars are never made available to
the historical execution studies. No selection, score or price is printed.
"""
import json
from collections import Counter
import numpy as np
from ... import data
from ...evaluate import emit
from ..observations import capture
from ..features import features
from ..breadth import market
from ..orders import Bid,execute
from .execution import plan,rise
from .clocksample import LOCAL

LAST='20261216'


def check_quotes(q,tape,market,day):
    for i,(code,days) in enumerate(tape):
        d=days.get(day)
        if not d:continue
        price=market.get((i%2,code.encode('ascii')))
        q['reference']+=1
        if not price:continue
        actual=list(map(int,price[5:10]))
        observed=d['ohlcv']
        assert len(actual)==len(observed)==5
        q['quotes']+=1
        for field,m,x in zip('OHLCV',actual,observed):
            if x is None:continue
            q[field]+=1
            q[field+'OK']+=int(x==m)
        if d['complete']:
            q['complete']+=1
            q['allPrices']+=int(observed[:4]==actual[:4])
            q['allItems']+=int(observed==actual)
        if d['late'] is not None:
            q['late']+=1
            q['lateOK']+=int(d['late']==actual[3])


def match(row,keys,market,tape):
    import b_tracking
    ids={k:j for j,k in enumerate(keys)}
    day=row['date']
    offset=[]
    closes=0
    openings={}
    lookup={k:d for k,d in tape}
    for s in row['stocks']:
        k=b_tracking.identity(s)
        px=market[k]
        closes+=int(px[8]==s['close'])
        offset.append(ids[k])
        current=lookup.get(s['code'],{})
        ref=current.get(row['entry'],{})
        same=current.get(day,{}).get('ohlcv',[None]*4)[3]==px[8]
        if same and 'touch' in ref:
            openings[ids[k]]=[int(ref['touch']),int(ref['proof'])]
    assert len(set(offset))==10
    return dict(date=day,entry=row['entry'],allow=row['allow'],timely=row['timely'],
                offset=offset,closes=closes,observed=list(openings.items()))


def restore(store,key,root):
    import b_tracking
    obj=json.loads(store.read(b_tracking.PREFIX+LAST,key)['track.json'])
    assert obj['version']==b_tracking.VERSION
    records=b_tracking.public_days(obj['days'])
    index={r['date']:r for r in records}
    assert records[-1]['date']==LAST and len(index)==b_tracking.WINDOW
    sample=json.loads(LOCAL.read_text()) if LOCAL.exists() else {}
    tape=sample.get('tape',[])
    state=dict(matched=int(sample.get('matched',False)),names=len(tape),fields={},anchors=[])
    q=Counter()
    def frames():
        stream=data.b.rank_ic.stream(store,key,reader=capture(root,end=LAST))
        for frame,names in stream:
            day,prices,keys,x,_=frame
            if day in index:
                assert np.isfinite(x).all()
                state['anchors'].append(match(index[day],keys,prices,tape))
                if tape:check_quotes(q,tape,prices,day)
            yield frame,names
    data.save_panel(frames(),root,end=LAST)
    state['fields']=dict(q)
    (root/'aligned.json').write_text(json.dumps(state,allow_nan=False))
    if LOCAL.exists():LOCAL.unlink()


def study(db):
    state=json.loads((db.root/'aligned.json').read_text())
    rows=state['anchors']
    assert db.dates[-1]==LAST and db.dates[-len(rows):]==[r['date'] for r in rows]
    emit('rsClocks',same=state['matched'],names=state['names'],**state['fields'])
    db.train_b(first=2016)
    raw=db.top(db.base,allowed=(db.year==2026))
    start=db.days-len(rows)
    f=features(db,first=rows[0]['date'])
    v=market(db,f,f.rsi5)
    a=plan(db,raw,'regular')
    orders=rise(a)
    idx={ix:i for i,ix in enumerate(a.ix)}
    cases=[]
    for t,r in enumerate(rows,start):
        expected=[int(db.ptr[t]+k) for k in r['offset']]
        top=raw[t]
        last=t==db.days-1
        if not last:assert r['entry']==db.dates[t+1]
        assert len(top)==len(expected)==10
        js=[idx[k] for k in expected if k in idx]
        same=[k==m for k,m in zip(top,expected)]
        assert len(js)==10 and all(same)
        assert db.allowed[t]==r['allow'] and r['closes']==10
        rec=Counter(sessions=1,ranked=len(expected),matched=sum(same),closes=r['closes'],
                    gates=int(db.allowed[t]==r['allow']),sealed=int(r['timely']),
                    permitted=int(db.allowed[t]),recovery=int(not db.allowed[t] and v.rate[t]>=.10),
                    available=int(not last))
        if not last:
            rec.update(observable=10,proof=int(a.base.fill[js].sum()),touch=int(orders.fill[js].sum()))
            if r['allow']:
                rec.update(active=10,activeProof=int(a.base.fill[js].sum()),
                           activeTouch=int(orders.fill[js].sum()))
                if r['timely']:
                    rec.update(timelyOffers=10,timelyProof=int(a.base.fill[js].sum()),
                               timelyTouch=int(orders.fill[js].sum()))
            for k,(touch,proof) in r['observed']:
                j=idx[int(db.ptr[t]+k)]
                rec.update(crossN=1,minuteTouch=touch,minuteProof=proof,dailyTouch=int(orders.fill[j]),
                           dailyProof=int(a.base.fill[j]),different=int(proof!=a.base.fill[j]),
                           allowedCross=int(r['allow']))
        cases.append(rec)
    for key,z in [('archive',cases),('prior',cases[:-3]),('twoEntries',cases[-3:-1]),('pending',cases[-1:])]:
        counts=sum(z,Counter())
        if counts['crossN']<10:
            counts=Counter({k:v for k,v in counts.items() if k not in
                            ('minuteTouch','minuteProof','dailyTouch','dailyProof','different')})
        emit('rsClock',period=key,last=LAST,**counts)
