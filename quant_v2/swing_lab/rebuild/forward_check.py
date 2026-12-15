"""Read-only prospective test of a *B* entry condition. No backfill or refresh.

Start after the decision to investigate joint recoveries. Use the 120 existing
B journal dates following preregistration, then 20 dates for final settlement.
This does not generate new daily signals, issue orders or alter a checkpoint.
"""
import datetime as dt
import hashlib
import json
from types import SimpleNamespace
import numpy as np

import b_tracking
import b_web as b
import collect
import posting
from swing_sim import tax
from ..data import HOLD,SEG,C,O,RAW
from .book import Strategy,TESTS,replay
from .settlement import reconcile

START='20261216'
PREVIOUS='20261215'
COUNT=120


def sessions():
    days=[START]
    assert b.next_open(PREVIOUS)==START
    for _ in range(COUNT+HOLD-1):
        days.append(b.next_open(days[-1]))
    return days


def is_joint(previous,x):
    """The 20-day breadth passes B; 60-day breadth is weak and 20-day breadth rises."""
    a,q=(x[:,[20,21]]>0).mean(0)
    return bool(a>=.50 and q<.45 and a>(previous[:,20]>0).mean())


def saved(store,key,day,source,now):
    """Never reconstruct a ranking from final prices. Reject conflicting sources."""
    assets=[name for name in store.assets if name.startswith(b_tracking.PREFIX+day+'-')]
    if not assets:return None
    if len(assets)!=1 or not b_tracking.ASSET.fullmatch(assets[0]):
        raise ValueError('ambiguous archive')
    name=assets[0]
    meta=store.request('/releases/assets/'+str(store.assets[name]))
    record=json.loads(store.read(b_tracking.PREFIX+day,key)['track.json'])
    if meta['name']!=name or meta['state']!='uploaded':
        raise ValueError('server identity')
    if record['version']!=b_tracking.VERSION or record['source']!=source:
        raise ValueError('source')
    sign=record['days'][-1]
    if sign['date']!=day or sign['entry']!=b.next_open(day):
        raise ValueError('journal day')
    gen=dt.datetime.fromisoformat(record['generated'])
    confirmed=dt.datetime.fromisoformat(meta['updated_at'])
    if gen.tzinfo is None or confirmed.tzinfo is None or max(gen,confirmed)>now:
        raise ValueError('missing or future timestamp')
    if (confirmed-gen).total_seconds() < -2:
        raise ValueError('completion order')
    for stamp in (gen,confirmed):
        local=stamp.astimezone(collect.KST).strftime('%Y%m%d%H%M%S')
        if not (day+'153000'<=local<sign['entry']+'090000'):
            return None
    return sign if sign['timely'] else None


def validated(frame,sign):
    day,prices,keys,x,_=frame
    above=int((x[:,20]>0).sum())
    if (sign['date']!=day or sign['total']!=len(x) or sign['above']!=above
            or sign['allow']!=(2*above>=len(x)) or len(sign['stocks'])!=10):
        raise ValueError('original market')
    by_code={c:i for i,c in enumerate(keys)}
    rows=[b_tracking.identity(item) for item in sign['stocks']]
    if len(set(rows))!=10:raise ValueError('duplicate')
    for k,stock in zip(rows,sign['stocks'],strict=True):
        j=by_code[k]
        p=np.asarray(prices[k],float)
        if (abs(stock['stop']-np.clip(2*x[j,32],.04,.12))>1.e-8
                or stock['close']!=round(p[C]*p[RAW]/p[O])):
            raise ValueError('journal mismatch')
    return [(k,x[by_code[k]]) for k in rows] if sign['allow'] else []


def assemble(frames,journals):
    """A compact price panel for the names that occurred in the sealed lists."""
    days=sessions()
    if [x[0] for x in frames]!=[PREVIOUS]+days or len(journals)!=COUNT:
        raise ValueError('incomplete calendar')
    primary=[[] for _ in days]
    common=[[] for _ in days]
    ids={}
    stamps=[];sids=[];points=[]
    for t,doc in enumerate(journals):
        if not doc:raise ValueError('unconfirmed session')
        rows=validated(frames[t+1],doc)
        for key,feat in rows:
            primary[t].append(len(stamps))
            sids.append(ids.setdefault(key,len(ids)))
            points.append(feat)
            stamps.append(t)
        if is_joint(frames[t][3],frames[t+1][3]):
            common[t]=primary[t][:]
    tape=np.zeros((1+len(days)*len(ids),7))
    lut=np.zeros((len(days),len(ids)),int)
    for t,frame in enumerate(frames[1:]):
        for key,i in ids.items():
            p=frame[1].get(key)
            if p:
                j=1+t*len(ids)+i
                tape[j,:6]=p[:6]
                if not np.isfinite(tape[j,:6]).all() or np.any(tape[j,:6]<=0):
                    raise ValueError('quote')
                lut[t,i]=j
    x=np.asarray(points) if points else np.empty((0,50))
    db=SimpleNamespace(t=np.array(stamps,int),dates=days,lut=lut,tape=tape,
             sid=np.array(sids,int),x=x,stops=np.clip(2*x[:,32],.04,.12),tax=np.array([tax(d) for d in days]))
    return db,{'B':primary,'jointB':common}


def accounts(frames,journals):
    """Private, cumulative cash results only. A forced final settlement is flagged."""
    db,plans=assemble(frames,journals)
    output={}
    for k,rows in plans.items():
        active=[t for t,row in enumerate(rows) if row]
        output[k]={'signals':len(active)}
        for s in ('strict','std'):
            r=replay(db,Strategy(rows),(0,len(db.dates)-1),TESTS[s])
            reconcile(db,r,TESTS[s])
            metrics=r.metrics()
            stats={z:metrics[z] if np.isfinite(metrics[z]) else None
                   for z in ('total','dd','n','win','avg','gain','loss','exposure','break','end')}
            stats['entryDays']=len({u.day for u in r.trades})
            stats['complete']=not any(u.reason=='end' or u.day>COUNT for u in r.trades)
            output[k][s]=stats
    return output


def read_private(store,key,now):
    """The 120-session window is a data-quality checkpoint, never proof of superiority."""
    days=sessions()
    target=posting.target(now)
    result=dict(start=START,through=days[COUNT-1],after=days[-1],received=0,valid=0,missing=0,
                status='PENDING')
    if target<START:return result,None
    _,_,plan,done,lineage=b.fs.partitions(store,b.panel.baseline())
    if len(done)!=len(plan):
        raise ValueError('missing features')
    prefix=b.fs.PREFIX
    stamps=[k[len(prefix):] for k in plan if len(k)==len(prefix)+8 and k>=prefix+START]
    have=stamps[:len(days)]
    if not have:return result,None
    if have!=days[:len(have)] or stamps[-1]>target:raise ValueError('calendar gap')
    journals=[]
    for day in have[:COUNT]:
        part=prefix+day
        source=hashlib.sha256(b.encode([done[part],lineage[part]])).hexdigest()
        journals.append(saved(store,key,day,source,now))
    result.update(received=len(journals),valid=sum(x is not None for x in journals),
                  missing=sum(x is None for x in journals))
    if result['missing']:
        result['status']='INCOMPLETE'
        return result,None
    if len(have)<len(days):return result,None
    rows,_,_=b.latest_frames(store,key,len(stamps)+1)
    outcome=accounts([f for f,_ in rows[:len(days)+1]],journals)
    result['status']='QUALITY_REVIEW'
    return result,outcome


def report(store,key,now):
    status,_=read_private(store,key,now)
    print('REBUILD_PROSPECTIVE',status['start'],status['through'],status['after'],
          status['received'],status['valid'],status['missing'],status['status'],flush=True)
