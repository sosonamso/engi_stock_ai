"""One held-back date. Only summary statistics leave the isolated runner."""
from collections import Counter
from functools import partial
import hashlib
import json
import os
import sys
import traceback
import numpy as np
from ...evaluate import emit
from ..orders import Bid
from . import recent
from .panelstats import Case
from .venues import normal,quality
from .parity import decide,result,rules
from nh_next_close import DAY


def digest(object_):
    text=json.dumps(object_,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)
    return hashlib.sha256(text.encode('ascii')).hexdigest()


def frozen(before):
    if before['date']!=recent.LAST or before['entry']!=DAY or not before['allow'] or not before['timely']:
        raise ValueError('unsealed prior signal')
    if len(before['stocks'])!=10:raise ValueError('top')
    return [(s['market'],s['code'],s['close'],s['stop']) for s in before['stocks']]


def prior():
    import b_web as b
    import b_tracking as tracker
    key=os.environ['KRX_TOKEN'].strip()
    store=b.Draft()
    obj=json.loads(store.read(tracker.PREFIX+recent.LAST,key)['track.json'])
    assert obj['version']==tracker.VERSION
    before=tracker.public_days(obj['days'])[-1]
    return store,before


def fingerprint(db,codes):
    assert db.dates[-1]==recent.LAST and db.allowed[-1] and db.timely[-1] and len(codes)==233
    z=[]
    for ix in db.top[-1]:
        s=db.sid[ix]
        z.append([codes[s],int(db.ohlcv[-1,s,3]),float(db.x[ix,32]),float(db.x[ix,44])])
    return digest([recent.LAST,DAY,codes,z])


def prepare():
    _,before=prior()
    locked=frozen(before)
    recent.inputs()
    root=recent.folder()
    db=recent.database(root/'session.npz')
    codes=json.loads((root/'universe.json').read_text())
    assert [codes[db.sid[j]] for j in db.top[-1]]==[s[1] for s in locked]
    emit('rsStamp',day=recent.LAST,next=DAY,eligible=1,timely=1,n=len(locked),mixed=len(codes),
         digest=fingerprint(db,codes),reference=digest(locked))
    print('LAB_COMPLETE nh_stamp',flush=True)


def daily_digest(rows):
    if len(rows)<80:return None
    return digest([[i,list(map(int,v[:5]))] for i,v in sorted(rows.items())])


def verify():
    import b_web as b
    import b_tracking as tracker
    root=recent.folder()
    codes=json.loads((root/'universe.json').read_text())
    lookup={code:s for s,code in enumerate(codes)}
    store,before=prior()
    key=os.environ['KRX_TOKEN'].strip()
    newest=json.loads(store.read(tracker.PREFIX+DAY,key)['track.json'])
    prior_signal=frozen(before)
    history=tracker.public_days(newest['days'])
    assert history[-1]['date']==DAY
    restored=history[-2]
    assert prior_signal==frozen(restored)
    frames,_,_=b.latest_frames(store,key,6,reader=partial(b.data.frame,bars=True))
    data=next(d for d,_ in frames if d[0]==DAY)
    rows={}
    for (market,code),p in data[1].items():
        k=lookup.get(code.decode('ascii'))
        if k is not None and p:
            assert k not in rows
            rows[k]=list(map(int,p[5:10]))
    num=matched=marked=0
    for s in restored['stocks']:
        k=lookup[s['code']]
        if k in rows:
            num+=1
            matched+=int(s['opening']==rows[k][0])
            if s['returns'][0] not in (None,'missing'):
                marked+=int(abs(s['returns'][0]-(rows[k][3]/rows[k][0]-1))<1.e-7)
    emit('rsAfter',day=DAY,paired=num,matched=matched,retained=len(prior_signal),
         marked=marked,mixed=len(rows),digest=daily_digest(rows),reference=digest(prior_signal),
         newTimely=int(history[-1]['timely']))
    print('LAB_COMPLETE nh_confirm',flush=True)


def cases(db,raw):
    decisions={}
    eligible=set(db.top[-1])
    high=set(sorted(eligible,key=lambda j:(db.x[j,32],db.top[-1].index(j)))[-2:])
    for ix in db.top[-1]:
        decisions[db.sid[ix]]=min(5.e6 if ix in high else 1.e7,np.expm1(db.x[ix,44])*.005)
    base=set(db.public.tolist())
    daily={s:r['daily'] for s,r in enumerate(raw) if r and r.get('daily')}
    labels={'market':set(range(len(raw))),'public':base,'signal':set(decisions)}
    cohorts={k:[] for k in labels}
    audit={k:Counter(n=len(z)) for k,z in labels.items()}
    for s,row in daily.items():
        prev=int(db.ohlcv[-1,s,3])
        d=normal(DAY,raw[s].get('minutes',[]))
        a=quality(d,row[:5])
        a['daily']=1
        a['stable']=int(prev>0 and abs(row[3]-prev)==row[5])
        good=a['stable'] and a.get('verified')
        a['used']=int(bool(good))
        for name,ids in labels.items():
            if s not in ids:continue
            audit[name].update(a)
            if name=='market' or not good:continue
            amount=decisions[s] if name=='signal' else 1.e7
            board=int(db.exchange_data[db.lut[-1,s],1])
            cohorts[name].append(Case(s,prev,board,d,budget=amount))
    return audit,cohorts,daily_digest(daily)


def summary(cases,kind,group):
    events=[c.signal(Bid('plus1')) for c in cases]
    inputs=[result(c,decide(c,e,kind,rules()[kind]),c.budget) for c,e in zip(cases,events)]
    q=Counter()
    for row in inputs:q.update(row)
    out={k:q[k] for k in ('n','enabled','fills','full','partial')}
    out.update(triggers=sum(e.trigger>=0 for e in events),proof=sum(bool(e.proof) for e in events))
    if q['n']>=10 and q['fills']>=10:
        out.update(share=100*q['share']/q['n'],invested=100*q['capital']/q['wanted'],
                   closeEV=q['ret']/q['n'],win=100*q['win']/q['fills'])
    return out


def assess():
    root=recent.folder()
    db=recent.database(root/'session.npz')
    codes=json.loads((root/'universe.json').read_text())
    raw=json.loads((root/'next.json').read_text())
    assert len(raw)==len(codes)
    checks,groups,compared=cases(db,raw)
    emit('rsRead',day=DAY,prior=fingerprint(db,codes),digest=compared)
    for k,stats in checks.items():
        emit('rsForwardAudit',group=k,**stats)
    for k in ('signal','public'):
        if k=='signal' and len(groups[k])!=10:continue
        if len(groups[k])<10:continue
        for label in ('start','breakout','hold'):
            emit('rsForward',group=k,mode=label,day=DAY,**summary(groups[k],label,k))
    print('LAB_COMPLETE nh_forward',flush=True)


if __name__=='__main__':
    try:{'prepare':prepare,'assess':assess,'confirm':verify}[sys.argv[1]]()
    except Exception as exc:
        print('NH_BARS_ERROR',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
