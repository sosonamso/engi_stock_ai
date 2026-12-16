"""Two nonidentifying columns kept only beside the runner-local tape."""
import csv, io
import numpy as np
from .. import data


def capture(root, *, end=data.END):
    """Wrap the verified frame reader without changing any previous observation."""
    path=root/'amount_market'
    with path.open('wb') as f:
        np.zeros(2,dtype='<i8').tofile(f)
    def read(day,payload,arr):
        frame,names=data.b.data.frame(day,payload,arr,bars=True)
        if day<=end:
            rows=csv.reader(io.StringIO(payload.decode('utf8'),newline=''))
            next(rows)
            aux=[]
            for row,(k,bar) in zip(rows,frame[1].items(),strict=True):
                if not bar:continue
                assert k==(int(row[1]=='KOSDAQ'),row[2].encode('ascii'))
                amount=int(row[9]) if row[9].isdigit() else 0
                aux.append((amount,k[0]))
            with path.open('ab') as f:np.asarray(aux,dtype='<i8').tofile(f)
        return frame,names
    return read


def extra(db):
    if not hasattr(db,'exchange_data'):
        mem=np.memmap(db.root/'amount_market',dtype='<i8',mode='r').reshape(-1,2)
        assert len(mem)==len(db.tape) and np.isin(mem[:,1],[0,1]).all()
        db.exchange_data=mem
    return db.exchange_data


def begin(db,ix):
    t,s=db.t[ix],db.sid[ix]
    j=db.lut[t,s]
    assert (j>0).all()
    return t,s,db.tape[j],extra(db)[j,1]


def market_inputs(db):
    from ..evaluate import emit
    a=extra(db)
    good=db.lut[db.t,db.sid]
    actual=a[good,0]>0
    for m in [0,1]:
        q=a[good,1]==m
        emit('rsCover',market=m,observations=q.sum(),turnover=(q&actual).sum(),
             missing=(q&~actual).sum(),start=db.dates[db.t[q].min()],last=db.dates[db.t[q].max()])
