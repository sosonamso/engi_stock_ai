"""Exploratory extension prompted by a recent-period sensitivity test.
Reuse the exact comparison engine; only the winner's deadline changes.
"""
import sys
import traceback
import numpy as np
from trail_study import Study, training_input, BASE, PART, PERIODS, pack, emit, HASH

LIMITS=(40,60,10000)
BRIEF='cagr dd'.split()
HDETAIL='cagr dd ret trades win avg life exposure hit again partial trails negative forced unknown top'.split()
def extended(s):
    for p in PERIODS:s.check(p)
    print('TRAIL_REPLAY_OK',flush=True)
    count=0
    for p in ['select','eval','full','check','ytd']:
        a=s.run(BASE,p)[0]
        emit('base '+p,pack(a,HDETAIL))
        for k in PART:
            rows=[]
            for days in LIMITS:
                obj,curve,tr=s.run(k,p,days=days)
                row=pack(obj,HDETAIL if p in ('eval','full') else BRIEF)
                if p in ('eval','full'):
                    won=tr[tr[:,7]>=0]
                    hold=won[:,4]-won[:,0]+1
                    row.extend([(hold>20).sum(),(hold>40).sum(),(hold>60).sum(),
                                hold.max(initial=0),((won[:,5]==6)&(hold>20)).sum()])
                if p=='eval':
                    for item in tr:
                        net,j,stage=s.standalone(item,k,s.windows[p][1],days)
                        if abs(net-item[6])>1e-8 or j!=item[4] or stage!=item[9]:
                            raise ValueError('replay')
                    count+=len(tr)
                    i,j,_=s.windows[p]
                    annual=[curve[max(t for t in range(i,j+1) if s.dates[t].startswith(str(y)))-i]
                            for y in range(2024,2027)]
                    row.extend(np.array(annual)/np.r_[1e8,annual[:2]]-1)
                rows.append(row)
            emit('x '+p+' '+k,rows)
    emit('audit',count)
    print('TRAIL_AUDIT_OK',count,flush=True)
    print('RS_COMPLETE',HASH.hexdigest(),flush=True)
if __name__=='__main__':
    try:extended(Study(*training_input()))
    except Exception as exc:
        print('TRAIL_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
