"""Auxiliary private flags for a single offline archive audit. No uploads."""
import csv
import io
import numpy as np
import clean
from ...data import END,RAW,O,C,SEG

NAME,SHARES,REFERENCE,FLAG,ORDINARY,STALE=range(6)
SAME,ZERO,OTHER,GONE,BASIS,CHANGED=range(6)


def integer(v):
    return int(v) if v.isdigit() else 0


def attach(reader,root):
    path=root/'segment-notes'
    np.zeros((1,6),dtype='<i8').tofile(path)
    names={}
    previous={}
    silent={}
    holes=[]
    count=0
    def wrap(day,payload,arr):
        nonlocal previous,count,silent
        frame,named=reader(day,payload,arr)
        if day>END:return frame,named
        rows=csv.reader(io.StringIO(payload.decode('utf8'),newline=''))
        if next(rows)!=clean.COLUMNS:raise ValueError('event schema')
        side=[]
        valid={}
        paused={}
        for r,(key,price) in zip(rows,frame[1].items(),strict=True):
            assert key==(int(r[1]=='KOSDAQ'),r[2].encode('ascii'))
            old=previous.pop(key,None)
            name=names.setdefault(r[3],len(names)+1)
            common=int(r[13] in clean.COMMON)
            if not price:
                kind=ZERO if r[12]=='NO_VOLUME' else OTHER
                if old:holes.append((old,kind))
                if kind==ZERO and common and (old or silent.get(key)==name):
                    paused[key]=name
                continue
            count+=1
            valid[key]=count
            flag=BASIS if r[15]=='BASIS_CHANGE' else (SAME if r[15]=='NORMAL' else CHANGED)
            side.append((name,integer(r[11]),integer(r[14]),flag,common,int(silent.get(key)==name)))
        holes.extend((a,GONE) for a in previous.values())
        previous=valid
        silent=paused
        with path.open('ab') as f:np.asarray(side,dtype='<i8').tofile(f)
        if day==END:np.save(root/'empty-observations.npy',np.asarray(holes,dtype=np.int64).reshape(-1,2))
        return frame,named
    return wrap


def load(db):
    side=np.memmap(db.root/'segment-notes',dtype='<i8',mode='r').reshape(-1,6)
    absent=np.load(db.root/'empty-observations.npy',allow_pickle=False)
    assert len(db.tape)==len(side)
    return side,dict(absent.tolist())


def kind(db,aux,k,t):
    side,missing=aux
    a,b=db.lut[t-1:t+1,k]
    assert a and db.tape[a,SEG]!=db.tape[b,SEG]
    if not b:return missing[a]
    return BASIS if side[b,FLAG]==BASIS else CHANGED


def previous(db,t,k):
    p=db.tape[db.lut[t,k]]
    assert p[O]>0
    return int(round(p[C]*p[RAW]/p[O]))


def restored(db,aux,k,first,t,loose=False):
    """May only use the two observed rows plus continuity flags through t."""
    side,_=aux
    init=kind(db,aux,k,first)
    if init!=ZERO and not loose:return 0.
    a,b=db.lut[first-1,k],db.lut[t,k]
    if not a or not b or min(side[a,ORDINARY],side[b,ORDINARY])!=1:return 0.
    if side[a,NAME]!=side[b,NAME] or not side[a,NAME]:return 0.
    if not loose and not side[b,STALE]:return 0.
    shares,new=side[a,SHARES],side[b,SHARES]
    old=previous(db,first-1,k)
    ref=side[b,REFERENCE]
    if min(new,shares,old,ref)<=0:return 0.
    if new==shares and ref==old:return 1.
    if init==ZERO and side[b,STALE]:
        event,scale=clean.link(old,int(shares),int(new),int(ref),previous(db,t,k))
        if event in ('SPLIT_LIKE','MERGE_LIKE'):return scale
    return 0.
