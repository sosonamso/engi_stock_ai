"""Liquidity comparison for one subsequent close. No broker, archive or model writes."""
import datetime as dt
import os,json
from pathlib import Path
import numpy as np
from ... import data
from ...evaluate import emit
from ..observations import capture,extra
from .clock import match
from .nu_inputs import LAST,DAY,phase,map_rows,weights,ticket_book,digest,frozen
from .nuroute import swap,cut
from .priority import compare
from .nu_daily import value
from .nu_tape import require_offline

BOOKS=('B','NU','lower','higher','pair')


def timecheck(now):
    after=now>=dt.datetime(2026,12,17,6,35,tzinfo=dt.timezone.utc)
    phase(now,after)
    return after


def current():
    return timecheck(dt.datetime.now(dt.timezone.utc))


def read():
    import b_tracking as tracker
    import b_web as b
    if os.environ.get('NHPLUG_APP_KEY')or os.environ.get('NHPLUG_APP_SECRET'):raise ValueError('isolated')
    after=current()
    root=data.folder()
    root.mkdir(mode=0o700)
    store=b.Draft()
    key=os.environ['KRX_TOKEN'].strip()
    def opening(day):
        r=json.loads(store.read(tracker.PREFIX+day,key)['track.json'])
        rows=tracker.public_days(r['days'])
        if not (r['version']==tracker.VERSION and rows[-1]['date']==day):raise ValueError('archive')
        return rows
    prior=opening(LAST)[-1]
    old=frozen(prior)
    if after and old!=frozen(opening(DAY)[-2]):raise ValueError('changed')
    def frames():
        ok=False
        for frame,names in b.rank_ic.stream(store,key,reader=capture(root,end=LAST)):
            t,market,keys,x,_=frame
            if t==LAST:
                z=match(prior,keys,market,[])
                z.update(symbols=[k.decode('ascii')for _,k in keys],close=[int(market[k][8])for k in keys])
                assert np.isfinite(x).all()and len(set(z['symbols']))==len(keys)
                (root/'snapshot.json').write_text(json.dumps(z,allow_nan=False))
            if t==DAY and after:
                q={v.decode('ascii'):[int(i),int(p[0]),*map(int,p[5:10]),float(p[5]/p[1])]
                    for (i,v),p in market.items() if p and p[1]>0}
                if len(q)<100:raise ValueError('coverage')
                (root/'after.json').write_text(json.dumps(q,allow_nan=False))
                ok=True
            yield frame,names
        if ok!=after:raise ValueError('subsequent date')
    data.save_panel(frames(),root,end=LAST)


def extend(db,z,w):
    base=map_rows(db,[z],w)[0]
    header=ticket_book(base)
    t=db.days-1
    sl=db.sl(t)
    a,b=(db.design(t)@w).T
    v=db.x[sl,44]
    x,y=(np.lexsort((-v,-m))for m in (a,b))
    ranked=swap(x,y,np.expm1(v.astype(float))>=cut(100))
    ranked['pair']=compare(a,b,v)['pair']
    result={}
    for k in BOOKS:
        q=[]
        for j in ranked[k]:
            pos=sl.start+j
            sid=int(db.sid[pos])
            h=db.lut[t,sid]
            p=db.tape[h]
            board=int(extra(db)[h,1])
            raw=round(p[data.C]*p[data.RAW]/p[data.O])
            assert p[data.SEG]and raw==z['close'][j]
            q.append([z['symbols'][j],sid,board,int(p[data.SEG]),raw,
                float(db.x[pos,32]),float(v[j]),float(p[data.RAW]/p[data.O])])
        changed={**base,'orders':{'B':q,'NU':q}}
        result[k]=ticket_book(changed)['books']['B']
        if k in header['books']:assert result[k]==header['books'][k]
    manifest=dict(date=LAST,entry=DAY,size=100,threshold=cut(100),books=result)
    return digest(header),manifest


def compare_day(manifest,prices):
    if manifest['date']!=LAST or manifest['entry']!=DAY or manifest['size']!=100 or manifest['threshold']!=cut(100):
        raise ValueError('manifest')
    for minute in (0,5):
        for entry in ('B','touch'):
            for k in BOOKS:
                q=manifest['books'][k]
                if len(q)!=10 or len({x[0]for x in q})!=10:raise ValueError('tickets')
                actual=[value(r,prices.get(r[0]),entry,100,minute)for r in q]
                v=[a for a in actual if a is not None]
                z=dict(model=k,minute=minute,entry=entry,n=len(q),verified=len(v),digest=digest(manifest))
                if len(v)==10:
                    total={j:sum(a[j]for a in v)for j in ('wanted','paid','fill','possible','eligible')}
                    z.update(fill=total['fill'],possible=total['possible'],eligible=total['eligible'],
                            offered=total['wanted']/1.e6,invested=total['paid']/1.e6,
                            used=100*total['paid']/total['wanted'])
                    if total['fill']==10:
                        z.update(mark=sum(a['paid']*a['ret'] for a in v)/1.e8,average=np.mean([a['ret']for a in v]))
                yield z


def study(db):
    require_offline()
    after=current()
    z=json.loads((db.root/'snapshot.json').read_text())
    subset,x=extend(db,z,weights(db))
    assert current()==after
    emit('rsShadow',phase='after'if after else 'before',date=LAST,entry=DAY,
         orders=50,reference=subset,digest=digest(x))
    if after:
        later=json.loads((db.root/'after.json').read_text())
        for q in compare_day(x,later):emit('rsShadowMark',**q)
