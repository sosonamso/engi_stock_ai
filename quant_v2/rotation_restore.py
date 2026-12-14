"""Collect rolling traded values and historical group IDs during the standard replay."""
from collections import deque
import csv
import io
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import swing_data as sd

START='20201201'
FINE='20260511'
END='20261211'

def download():
    from extra_public import industries,get,kst
    published,rev=json.loads(Path('extra_dates.json').read_text())['inds'][0]
    if kst(published)>=FINE+'000000':raise ValueError('source date')
    rows=industries(get('kyoujinkim/Intra_Trader',rev,'data/kr/sector.csv'))
    if len(rows)!=2529 or len(set(rows.values()))!=78:raise ValueError('reference size')
    Path('rotation_fine.json').write_text(json.dumps(rows))

def group_id(keys,names,book,fine):
    groups={};sub={}
    out=np.full((len(keys),2),-1,dtype='int32')
    for j,k in enumerate(keys):
        code=k[1].decode()
        ref=book.get(code)
        if ref and ref[0].replace(' ','')==names[k].replace(' ',''):
            out[j,0]=groups.setdefault(ref[1],len(groups))
        if code in fine:out[j,1]=sub.setdefault(fine[code],len(sub))
    return out

def amount(trail,keys):
    if len(trail)!=25:raise ValueError('calendar')
    x=np.array([[day.get(k,np.nan) for k in keys] for day in trail],dtype=float)
    x[~np.isfinite(x)|(x<=0)]=np.nan
    return np.column_stack((x[-5:].mean(axis=0),x[:-5].mean(axis=0)))

class Read:
    def __init__(self,books,fine):
        self.trail=deque(maxlen=25)
        self.books=books
        self.fine=fine
        self.rows={}
    def __call__(self,day,payload,arr):
        t,names=sd.frame(day,payload,arr)
        if '20200901'<=day<=END:
            it=csv.reader(io.StringIO(payload.decode('utf8'),newline=''))
            next(it)
            self.trail.append({(int(r[1]=='KOSDAQ'),r[2].encode('ascii')):int(r[9] or 0)
                               for r in it if r[12]=='OK'})
            if day>=START:
                book=self.books[max(k for k in self.books if k<=day)]
                keys=t[2]
                ids=group_id(keys,names,book,self.fine if day>=FINE else {})
                value=amount(self.trail,keys)
                self.rows[day]=np.column_stack((ids,value,t[3][:,[1,2,3]]))
        return t,names

def prepare():
    key=os.environ['KRX_TOKEN'].strip()
    if not key:raise ValueError('key')
    books=json.loads(Path('industries.json').read_text())
    if sorted(books)!=['20201201','20221004','20241002','20250602','20260401']:
        raise ValueError('snapshots')
    reader=Read(books,json.loads(Path('rotation_fine.json').read_text()))
    sd.build(sd.ic.stream(sd.Draft(),key,reader=reader),books)
    np.savez('rotation_side.npz',**reader.rows)
    print('ROT_SIDE',len(reader.rows),flush=True)

if __name__=='__main__':
    try:
        if sys.argv[1:] == ['--reference']:download()
        else:prepare()
    except Exception as exc:
        print('ROT_PREP_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
