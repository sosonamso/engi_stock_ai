"""Fixed comparisons after the main studies. Do not select parameters here."""
import sys,traceback
from flow_credit import Study, model, emit, HASH, pack, RANK, CASH, ACTIVE

# Each row specifies a control or a cash plan, a rank exit and a funding restriction.
CASES={
    'B':('B',False,False),'R':(ACTIVE,False,False),
    'E':('E',False,False),'Epool':('E5-10-0',False,False),
    'Erec':('E5-5-0',False,True),
    'F':('F',False,False),'Frec':('F5-10-3',False,True),
    'Fboth':('F5-10-3',True,True),
}
DETAIL='cagr ret dd trades win life exposure turnover extra rotations unknown fees maxnames'.split()
def summarize(s):
    s.replay()
    checked=0
    for label,(k,switch,limited) in CASES.items():
        if k in CASH:s.cfg[k]=(RANK[ACTIVE][:3]+CASH[k][3:]) if switch else CASH[k]
        for p in ('eval','full','check','ytd'):
            a,curve,_,_=s.run(k,p,limited=limited,audit=True)
            checked+=a['trades']
            data=pack(a,DETAIL)
            if p in ('eval','full'):
                for kw in (dict(cut=1.),dict(slip=.0015),dict(cut=1.,slip=.0015)):
                    stress=s.run(k,p,limited=limited,**kw)[0]
                    data.extend([stress['cagr'],stress['dd']])
            if p=='eval':
                i,j,_=s.ref.windows[p]
                ix=[t-i for t in range(i,j+1) if t==j or s.ref.dates[t][:6]!=s.ref.dates[t+1][:6]]
                emit('month '+label,(curve[ix]/1e8).tolist())
            emit('stats '+label+' '+p,data)
        emit('years '+label,[s.run(k,str(y),limited=limited)[0]['ret'] for y in range(2019,2027)])
    emit('audit',checked)
    print('FLOW_AUDIT_OK',checked,flush=True)
    print('RS_COMPLETE',HASH.hexdigest(),flush=True)

if __name__=='__main__':
    try:summarize(Study(*model()))
    except Exception as exc:
        print('FLOW_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
