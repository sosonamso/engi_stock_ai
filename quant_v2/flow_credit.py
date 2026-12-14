"""Funding sensitivity. The active switch comes from a retrospective screen."""
from flow_study import Study, model, emit, HASH, pack, RANK, CASH, GROUPS, choose
import sys, traceback

ACTIVE='R10-30-2'
FIELDS='cagr dd ret trades turnover exposure extra exbuy partial expnl rotations filled maxnames fees life drag'.split()
def summarize(s):
    s.replay()
    audited=0
    for p in ('select','eval','full'):
        for k in ('B','E','F','G',ACTIVE):
            emit('control '+p+' '+k,pack(s.run(k,p)[0],FIELDS))
        for mode in ('credit','switch','both'):
            results={}
            for k,params in CASH.items():
                s.cfg[k]=params if mode=='credit' else RANK[ACTIVE][:3]+params[3:]
                limited=mode!='switch'
                a=s.run(k,p,limited=limited,audit=p!='select')[0]
                results[k]=a
                data=pack(a,FIELDS) if p!='select' else [a['cagr'],a['dd']]
                if p!='select':
                    audited+=a['trades']
                    stress=s.run(k,p,limited=limited,slip=.0015)[0]
                    data.extend([stress['cagr'],stress['dd']])
                emit('case '+mode+' '+p+' '+k,data)
            if p=='select' and mode=='credit':
                emit('chosen',{g:choose(results,GROUPS[g]) for g in 'EFG'})
    emit('audit',audited)
    print('FLOW_AUDIT_OK',audited,flush=True)
    print('RS_COMPLETE',HASH.hexdigest(),flush=True)

if __name__=='__main__':
    try:summarize(Study(*model()))
    except Exception as exc:
        print('FLOW_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
