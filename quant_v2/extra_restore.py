"""Reuse the sealed research panel, never write per-issue data to the logs."""
import csv
import io
import json
import os
import sys
import traceback
import swing_data as sd

def reader(day,payload,arr):
    t,names=sd.frame(day,payload,arr)
    if '20260511'<=day<='20261211':
        rows=csv.reader(io.StringIO(payload.decode('utf8'),newline=''))
        next(rows)
        meta={(int(r[1]=='KOSDAQ'),r[2].encode('ascii')):(int(r[7]),int(r[11]))
              for r in rows if r[-1]=='1'}
        side=[[k[1].decode('ascii'),*meta[k],float(t[3][j,2])] for j,k in enumerate(t[2])]
        with open('extra_side.jsonl','a') as f:
            f.write(json.dumps([day,side],allow_nan=False)+'\n')
    return t,names

if __name__=='__main__':
    try:
        key=os.environ['KRX_TOKEN'].strip()
        if not key:raise ValueError('key')
        open('extra_side.jsonl','w').close()
        with open('industries.json') as f:
            sd.build(sd.ic.stream(sd.Draft(),key,reader=reader),json.load(f))
    except Exception as exc:
        print('EXTRA_PREP_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
