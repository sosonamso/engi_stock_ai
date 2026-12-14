"""Single dated, retrospective paper report. Keep the constituents private."""
import json, os, sys, traceback
from pathlib import Path
import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from flow_study import Study, model
DAYS=['20261207','20261208','20261209','20261210','20261211']
def build_panel():
    import swing_data as data
    # Keep only a transient index to identify names on the applicable signal date.
    table={}
    def frames():
        for frame,names in data.ic.stream(data.Draft(),os.environ['KRX_TOKEN'].strip(),reader=data.frame):
            d,prices,keys,x,g=frame
            if d in DAYS:
                table[d]=[[key[0],key[1].decode('ascii'),names[key]] for key in keys]
            yield frame,names
    data.build(frames(),{})
    Path('week-index.json').write_text(json.dumps(table))

def signal_index():
    table=json.loads(Path('week-index.json').read_text())
    dates,ptr,meta=json.loads(Path('days.json').read_text())
    rows=np.load('rows.npy',mmap_mode='r')
    market=np.load('market.npy')
    lookup={};breadth=[]
    for j,(day,*_) in enumerate(meta):
        if day not in DAYS:continue
        sel=rows[ptr[j]:ptr[j+1]]
        entries=table[day]
        assert len(sel)==len(entries)
        assert np.array_equal(sel[:,1],[k[0] for k in entries])
        lookup[day]={int(row[0]):name for row,name in zip(sel,entries)}
        assert len(lookup[day])==len(entries)
        breadth.append((round(len(entries)*market[j,0]),len(entries)))
    return lookup,breadth

def summarize(s,lookup,breadth):
    ref=s.ref
    dates=ref.dates
    assert dates[-5:]==DAYS and len(breadth)==5
    i,j=len(dates)-5,len(dates)-1
    ref.windows['week']=(i,j,365.2425/5.)
    bars=ref.bars
    gate=ref.cap.copy()
    assert all(gate[i+t]==float(2*a>=b) for t,(a,b) in enumerate(breadth))
    def describe(t,sid):
        m,code,name=lookup[dates[t]][sid]
        base=bars[t,sid];op=bars[t+1,sid];end=bars[j,sid]
        def valid(p):return bool(np.isfinite(p[0]) and base[0]==p[0])
        row=dict(signal=dates[t],rank=int(s.ranks[t,sid]),market=m,code=code,name=name,
                 width=min(.12,max(.04,float(ref.ref.atr[t,sid])*2)))
        def denom(p):return p[5]/p[1]
        row['close']=round(base[2]*denom(base))
        if valid(op):
            row['open']=round(op[5])
            row['gap']=op[1]/base[2]-1
        if valid(end):
            row['friday']=round(end[2]*denom(end))
            row['cc']=end[2]/base[2]-1
            if valid(op):row['oc']=end[2]/op[1]-1
        return row
    top=[describe(i,int(sid)) for sid in ref.orders[i]]
    assert [r['rank'] for r in top]==list(range(1,11))
    universe=[describe(i,k).get('oc') for k in lookup[DAYS[0]]]
    valid=[v for v in universe if v is not None]
    out=dict(breadth=breadth,top=top,benchmark=[len(valid),float(np.mean(valid)),float(np.median(valid))])
    for mode in ['single','daily','hypothetical']:
        ref.cap[:]=gate
        if mode!='daily':ref.cap[i+1:]=0.
        if mode=='hypothetical':ref.cap[i]=1.
        for rule in ['B','F5-10-3']:
            name=mode+rule[0]
            a,nav,tr,flows=s.run(rule,'week',audit=True,limited=rule!='B')
            tickets=[]
            mark=0.
            for x in tr:
                u,sid,qty=int(x[0]),int(x[1]),int(x[2])
                v,reason=int(x[4]),int(x[5])
                p=describe(u-1,sid)
                assert abs(x[3]-p['width'])<1e-8
                # Friday NAV adds back the costs of selling only unclosed lots.
                # Preserve fees and taxes on all sales actually signalled during the week.
                left=qty
                if x[10]:left-=int(qty*.25)
                if reason==6:mark+=x[12]*left/qty*(bars[v,sid,2]/bars[u,sid,1])*(1-.9995*(1-.00015-ref.ref.tax[v]))
                p.update(qty=qty,reason=reason,end=dates[v],net=x[6],cost=x[13],paid=x[14],
                         hit=dates[int(x[7])] if x[7]>=0 else None,pieces=int(x[10]))
                tickets.append(p)
            assert abs(1e8+sum(t['paid']-t['cost'] for t in tickets)-nav[-1])<.01
            out[name]=dict(trades=tickets,curve=nav.tolist(),net=a['ret'],marked=(nav[-1]+mark)/1e8-1,
                           fees=a['fees'],counts=[int(a[z]) for z in ('trades','hit','stop','unknown')])
            print('ACCOUNT',name,*out[name]['counts'],round(a['ret'],8),round(out[name]['marked'],8),flush=True)
    ref.cap[:]=gate
    for rule in 'BF':
        if gate[i]:assert out['single'+rule]==out['hypothetical'+rule]
        else:assert not out['single'+rule]['trades']
    print('WEEK_BREADTH',breadth,flush=True)
    for field in ['cc','oc']:
        vals=[p[field] for p in top if field in p]
        if vals:print('TOP_MEAN',field,len(vals),round(float(np.mean(vals)),9),sum(x>0 for x in vals),flush=True)
    print('UNIVERSE',*out['benchmark'],flush=True)
    return out

def seal(report):
    # Encrypt only the short dated report to the requester's single-use public key.
    # Raw panel, features, credentials and training files never enter the artifact.
    public=serialization.load_pem_public_key(Path('week_recipient.pem').read_bytes())
    key=AESGCM.generate_key(bit_length=256)
    iv=os.urandom(12)
    wrapped=public.encrypt(key,padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),algorithm=hashes.SHA256(),label=None))
    out=AESGCM(key).encrypt(iv,json.dumps(report,allow_nan=False).encode(),b'EngiStock-20261207')
    Path('week-summary.enc').write_bytes(wrapped+iv+out)

if __name__=='__main__':
    try:
        if sys.argv[1]=='prepare':build_panel()
        elif sys.argv[1]=='report':
            lookup,breadth=signal_index()
            s=Study(*model())
            original=s.run('B','eval')[0]
            assert abs(original['ret']-1.077510948)<1e-7 and original['trades']==327
            seal(summarize(s,lookup,breadth))
            print('WEEK_OK',flush=True)
        else:raise ValueError()
    except Exception as e:
        print('WEEK_ABORTED',type(e).__name__,[f.lineno for f in traceback.extract_tb(e.__traceback__)])
        sys.exit(1)
