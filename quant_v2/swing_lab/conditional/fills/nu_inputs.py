"""Freeze B and NU inputs independently of the quote step and of later observations."""
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
import numpy as np
from ... import data
from ...evaluate import emit
from ..observations import capture,extra
from . import recent
from .clock import LAST,match
from .forward import DAY,digest,frozen
from .learn_fits import coefficients,accumulate,cutoff
from .priority import compare,targets
from ..public_minutes import tickers

NAMES=('B','NU')
DAY0='20261130'
CALENDAR=dt.timezone(dt.timedelta(hours=9))


def phase(now,after):
    stamp=now.astimezone(CALENDAR).strftime('%Y%m%d%H%M')
    if after:
        if stamp<DAY+'1535':raise ValueError('close not available')
    elif not LAST+'1535'<=stamp<DAY+'0900':raise ValueError('not before open')


def restore():
    """This stage only reads from the owner's existing encrypted daily series."""
    import b_web as b
    import b_tracking as tracker
    if os.environ.get('NHPLUG_APP_KEY') or os.environ.get('NHPLUG_APP_SECRET'):raise ValueError('isolated')
    after=os.environ['AUDIT']=='nuverify'
    phase(dt.datetime.now(dt.timezone.utc),after)
    os.umask(0o077)
    root=data.folder()
    root.mkdir(mode=0o700)
    if after:recent.folder().mkdir(mode=0o700)
    key=os.environ['KRX_TOKEN'].strip()
    store=b.Draft()
    obj=json.loads(store.read(tracker.PREFIX+LAST,key)['track.json'])
    history=tracker.public_days(obj['days'])
    assert len(history)==60 and obj['version']==tracker.VERSION and history[-1]['date']==LAST
    ref=frozen(history[-1])
    anchor={h['date']:h for h in history}
    if after:
        new=json.loads(store.read(tracker.PREFIX+DAY,key)['track.json'])
        history2=tracker.public_days(new['days'])
        assert new['version']==tracker.VERSION and history2[-1]['date']==DAY and ref==frozen(history2[-2])
    def frames():
        stream=b.rank_ic.stream(store,key,reader=capture(root,end=LAST))
        found=[]
        for frame,names in stream:
            day,market,keys,x,_=frame
            if day in anchor:
                if not np.isfinite(x).all():raise ValueError('unavailable features')
                info=match(anchor[day],keys,market,[])
                info['symbols']=[code.decode('ascii')for board,code in keys]
                info['close']=[int(market[q][8])for q in keys]
                if len(set(info['symbols']))!=len(keys):raise ValueError('duplicate')
                found.append(info)
            if day==LAST:
                assert len(found)==60
                (root/'anchors.json').write_text(json.dumps(found,allow_nan=False))
            yield frame,names
    data.save_panel(frames(),root,end=LAST)
    if after:
        from functools import partial
        seen,_,_=b.latest_frames(store,key,6,reader=partial(b.data.frame,bars=True))
        market=next(f[1]for f,_ in seen if f[0]==DAY)
        q={v.decode('ascii'):[int(i),int(x[0]),*map(int,x[5:10]),float(x[5]/x[1])]
             for (i,v),x in market.items() if x and x[1]>0}
        if len(q)<100:raise ValueError('daily coverage')
        # Kept in a separate file, never attached to the ranking panel.
        (recent.folder()/'later.json').write_text(json.dumps(q,allow_nan=False))


def weights(db):
    if db.dates[-1]!=LAST:raise ValueError('panel cutoff')
    db.train_b(first=2026)
    ys=targets(db,first=2014)
    bank=accumulate(db,ys,np.zeros(db.days))
    out=[]
    for k in NAMES:
        mats,meta=cutoff(bank[k+'Raw'],2026)
        assert db.dates[meta['end']]<'20260101'
        w=coefficients(np.arange(250),mats)
        if k=='B':np.testing.assert_allclose(w,db.coefficients[2026,'B'],rtol=0,atol=1.e-7)
        emit('rsNuFit',mode=k,cutoff=db.dates[meta['end']],days=meta['days'],rows=meta['rows'])
        out.append(w)
    return np.column_stack(out)


def map_rows(db,anchors,w):
    meta=[]
    start=db.days-len(anchors)
    for t,z in enumerate(anchors,start):
        sl=db.sl(t)
        assert len(z['symbols'])==sl.stop-sl.start
        assert db.dates[t]==z['date'] and z['closes']==10 and z['allow']==db.allowed[t]
        assert z['entry']==(db.dates[t+1] if t+1<db.days else DAY)
        names=z['symbols']
        price=db.tape[db.lut[t,db.sid[sl]]]
        assert (price[:,data.SEG]>0).all()
        a,b=(db.design(t)@w).T
        q=compare(a,b,db.x[sl,44])
        assert q['B']==z['offset']
        orders={}
        for k in NAMES:
            rows=[]
            for j in q[k]:
                i=sl.start+j
                s=db.sid[i]
                board=int(extra(db)[db.lut[t,s],1])
                v=price[j]
                close=v[data.C]*v[data.RAW]/v[data.O]
                assert abs(close-z['close'][j])<.5
                rows.append([names[j],int(s),board,int(v[data.SEG]),round(close),
                    float(db.x[i,32]),float(db.x[i,44]),float(v[data.RAW]/v[data.O])])
            orders[k]=rows
        meta.append(dict(date=z['date'],entry=z['entry'],timely=z['timely'],allow=z['allow'],orders=orders))
    return meta


def ticket_book(latest):
    if not (latest['date']==LAST and latest['entry']==DAY and latest['allow'] and latest['timely']):
        raise ValueError('signal')
    result={}
    for k in NAMES:
        orders=latest['orders'][k]
        if len(orders)!=10 or len({row[0] for row in orders})!=10:raise ValueError('top')
        high=set(sorted(range(len(orders)),key=lambda j:orders[j][5])[-2:])
        result[k]=[[code,board,segment,close,atr,volume,ratio,.05 if j in high else .1]
            for j,(code,sid,board,segment,close,atr,volume,ratio)in enumerate(orders)]
    return dict(date=LAST,entry=DAY,books=result)


def write(db,meta,root,public):
    # Only sorted public-symbol strings are read by the existing quote reader.
    book={(r[0],r[1]) for row in meta for x in row['orders'].values()for r in x}
    inverse={k:i for k,i in book}
    assert len(inverse)==len(book) and len(set(inverse.values()))==len(book)
    codes=sorted(set(inverse)|set(public))
    if len(public)!=80 or not 80<=len(codes)<=680:raise ValueError('sample')
    ids={v:i for i,v in enumerate(codes)}
    n,h=len(meta),len(codes)
    t0=db.days-n
    # Store just the prior comparisons and market quotes. The quote
    # transport is never given identifiers of either ranked subset.
    raw=np.zeros((n,h,7),float)
    for code,k in inverse.items():
        p=db.tape[db.lut[t0:,k]]
        raw[:,ids[code]]=p
    orders=np.array([[[ids[z[0]]for z in day['orders'][k]]for day in meta]for k in NAMES])
    ticket=np.array([[[z[2:]for z in day['orders'][k]]for day in meta]for k in NAMES])
    np.savez(root/'two.npz',raw=raw,orders=orders,ticket=ticket,dates=db.dates[t0:],
        allowed=db.allowed[t0:],timely=[v['timely']for v in meta])
    (root/'universe.json').write_text(json.dumps(codes,ensure_ascii=True))
    return len(codes)


def build(after=False):
    if any(os.environ.get(k)for k in ('KRX_TOKEN','GH_TOKEN','NHPLUG_APP_KEY','NHPLUG_APP_SECRET')):
        raise ValueError('offline')
    os.umask(0o077)
    root=recent.folder()
    phase(dt.datetime.now(dt.timezone.utc),after)
    db=data.Panel()
    meta=map_rows(db,json.loads((db.root/'anchors.json').read_text()),weights(db))
    receipt=ticket_book(meta[-1])
    if after:
        (root/'committed.json').write_text(json.dumps(receipt,allow_nan=False))
        total=0
    else:
        total=write(db,meta,root,tickers(root/'cap.csv'))
    phase(dt.datetime.now(dt.timezone.utc),after)
    emit('rsNuSeal',phase='after'if after else 'before',date=LAST,entry=DAY,n=10,
        lists=len(meta),ranked=10*len(meta),timely=sum(i['timely']for i in meta),
        gate=sum(i['allow']for i in meta),mixed=total,digest=digest(receipt))
    shutil.rmtree(db.root)


if __name__=='__main__':
    try:
        if sys.argv[1]=='restore':restore()
        elif sys.argv[1]=='build':build(os.environ['AUDIT']=='nuverify')
        else:raise ValueError('command')
    except Exception as exc:
        print('NU_INPUT_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
