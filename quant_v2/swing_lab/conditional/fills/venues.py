"""Align Namuh end stamps with discrete session minutes and verified prices."""
from collections import Counter,defaultdict
import gzip
import json
import numpy as np
from ...data import SEG
from ...evaluate import emit
from ..minute_audit import Day,AUCTION,CONT
from .execution import plan
from .panelstats import Case


def normal(day,rows):
    """An hour-late day must have an identifiable delayed auction. A
    missing minute with no trades remains absent, never forward filled."""
    raw=np.array(rows,dtype='i8')
    if len(raw)<1 or raw.ndim!=2 or raw.shape[1]!=6:return None
    at,o,h,l,c,v=raw[np.argsort(raw[:,0])].T
    if at[-1]==AUCTION+60 and at[0]>=61:at=at-60
    if len(np.unique(at))!=len(at) or not (((at>0)&(at<=CONT))|(at==AUCTION)).all():return None
    if not ((l>0)&(v>0)&(h>=np.maximum(o,c))&(l<=np.minimum(o,c))).all():return None
    return Day(day,np.where(at==AUCTION,AUCTION,at-1),o,h,l,c,v)


def quality(d,official):
    if d is None:return dict(clock=0)
    o,h,l,c,v=official
    values=[d.o[0],max(d.h),min(d.l),d.c[-1],d.volume]
    report={k:int(real==reg) for k,real,reg in zip('OHLCV',values,official)}
    good=all(report[k] for k in 'OHLC')
    report.update(clock=1,closed=int(d.closed),bars=len(d.at),dense=int(d.full),
        prices=int(good),verified=int(good and d.closed),strict=int(good and d.closed and report['V']),
        higher=int(d.volume>v),lower=int(d.volume<v),first=int(d.at[0]==0))
    return report


def gather(root,db):
    key={d:t for t,d in enumerate(db.dates)}
    broad=set(db.public)
    requested={(s,t) for t in range(1,db.days) for s in db.sid[db.top[t-1]]}
    rank={int(j):k for row in db.top for k,j in enumerate(row)}
    high={row[i] for row in db.top for i in np.argsort(db.x[row,32],kind='stable')[-2:]}
    q=defaultdict(Counter)
    public,book=[],[]
    num=db.lut.shape[1]
    audit=Counter()
    for s in range(num):
        path=root/('series%d.gz'%s)
        if not path.exists():continue
        buf=defaultdict(list)
        with gzip.open(path,'rt',encoding='ascii') as f:
            for day,*row in json.load(f):
                if day in key:buf[key[day]].append(row)
        for t,bars in buf.items():
            day=db.dates[t]
            period='recent' if day>='20261214' else 'older'
            p=db.ohlcv[t,s]
            if not p[0]:
                audit['noDaily']+=1
                continue
            d=normal(day,bars)
            info=quality(d,p)
            for k in (period,'any','rank' if (s,t) in requested else None,
                      'sample' if s in broad else None):
                if k:
                    q[k].update(info)
                    q[k].update(dates=1)
            if not t:continue
            if not info.get('verified'):continue
            previous,current=db.tape[db.lut[t-1:t+1,s]]
            if previous[SEG]!=current[SEG]:
                audit['changed']+=1
                continue
            base=db.ohlcv[t-1,s,3]
            nxt=0
            if t+1<db.days and db.tape[db.lut[t+1,s],SEG]==current[SEG]:
                nxt=db.ohlcv[t+1,s,3]
            ix=(t-1)*num+s
            board=int(db.exchange_data[db.lut[t,s],1])
            if s in broad:
                scopes=['sample']
                if day>='20261209':scopes.append('week')
                if info['strict']:scopes.append('volume')
                public.append(Case(s,base,board,d,nxt,tuple(scopes),ix=ix))
            if ix not in rank:continue
            scopes=['rank']
            if db.allowed[t-1]:
                scopes.append('pass')
                if info['strict']:scopes.append('strict')
                if db.timely[t-1]:scopes.append('timely')
                if rank[ix]<3:scopes.append('three')
                else:scopes.append('others')
            else:scopes.append('off')
            if day>='20261215':scopes.append('added')
            amount=min(5.e6 if ix in high else 1.e7,np.expm1(db.x[ix,44])*.005)
            book.append(Case(s,base,board,d,nxt,tuple(scopes),budget=amount,ix=ix))
    for key,z in q.items():emit('rsIntegrity',group=key,**z)
    emit('rsSelection',public=len(public),top=len(book),potential=len(requested),
         passed=sum('pass' in x.flags for x in book),active=10*db.allowed[:-1].sum(),
         preopen=10*(db.allowed[:-1]&db.timely[:-1]).sum(),**audit)
    assert len(set(x.ix for x in book))==len(book)
    return public,book
