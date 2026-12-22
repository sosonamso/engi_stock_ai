"""Append-only pre-open shadow accounts. No broker access, orders or user trades."""
import copy
import hashlib,json,math,os,re,traceback
if __name__=='__main__':
    # The private research replay uses the same numerical kernels.
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                      OPENBLAS_CORETYPE='Haswell', NPY_DISABLE_CPU_FEATURES='AVX512F')
import numpy as np
from pathlib import Path
import swing_scores as scores
from swing_scores import b
from swing_sim import tax
from b_tracking import identity

PREFIX='forward1_'
VERSION='engistock.forward.1'
SIZE=262144
AAD=b'EngiStock/Forward/1'
START=100_000_000
FEE=.00015
SLIP=.0005

def account():
    return dict(nav=START,cash=START,peak=START,dd=0,lots=[],exits=0,broken=0)

def new():
    return dict(version=VERSION,base=account(),combo=account(),history=[],trades=0,wins=0,
                profit=0,totalReturn=0,skipped=0,missed=0,days=0,signals=0)

def signal(obj,frame,table,prev,clock):
    latest=obj['latest']
    day,px,keys,x,_=frame
    above=int((x[:,20]>0).sum());total=len(keys)
    oldAbove=int((prev[3][:,20]>0).sum());oldTotal=len(prev[2])
    if (day!=latest['date'] or prev[0]!=obj['dates'][-2] or (above,total)!=(latest['above'],latest['total'])
            or latest['allow']!=(2*above>=total) or b.next_open(day)!=latest['entry']):
        raise ValueError('market mismatch')
    stamp=clock.astimezone(b.collect.KST).strftime('%Y%m%d%H%M%S')
    timely=latest['timely'] and day+'153000'<=stamp<latest['entry']+'090000'
    weak=above*oldTotal<=oldAbove*total
    gate=not latest['allow'] and weak
    primary=[];watch=[];hints={}
    for i,k in enumerate(keys):
        code=k[1].decode()
        close,current,prior,_=obj['stocks'][code]
        rank,stats,stop=current
        old=prior[1][0] if prior and prior[1] is not None else None
        if rank>10 and (old is None or old<90):continue
        item=dict(code=code,name=table[k],market=b.factors.MARKETS[k[0]],close=close,stop=stop,
                  rank=rank,old=old,score=stats[0] if stats else None,segment=px[k][0],adjClose=px[k][2])
        if rank<=10:
            primary.append(item)
            hints[code]=dict(vol=round(float(x[i,40]),3),pivot=round(float(x[i,26]),6),
                trend=bool(x[i,20]>0),rankPrev=prior[0] if prior else None)
        if old is not None and old>=90:watch.append(item)
    primary.sort(key=lambda a:a['rank']);watch.sort(key=lambda a:a['rank'])
    if [a['code'] for a in primary]!=[a['code'] for a in latest['stocks']]:raise ValueError('rank mismatch')
    return dict(date=day,entry=latest['entry'],stamp=stamp,timely=timely,allow=latest['allow'],
        gate=gate,weak=weak,oversold=5*above<total,above=above,total=total,oldAbove=oldAbove,oldTotal=oldTotal,
        primary=primary,watch=watch[:10],count=len(watch),hints=hints)

def vcp_candidates(frames,obj):
    """Replay the research template with 220 bars and the last five setups."""
    from korea_trend import Template
    if len(frames)<225 or frames[-1][0][0]!=obj['date']:raise ValueError('VCP history')
    model=Template();model.load(None,None)
    for f,_ in frames[-225:-6]:model.warm(f)
    for f,names in frames[-6:]:
        # Evaluate the pattern even on wait days, then apply today's market gate separately.
        ranks=np.arange(1,len(f[2])+1) if f[0]!=obj['date'] else np.array(
            [obj['stocks'][k[1].decode()][1][0] for k in f[2]])
        model.observe([f],None,None,3,ranks,None)
    out=[]
    for k,_ in model.rows[-1][3]['vcp']:
        code=k[1].decode();close,(rank,stats,stop),_,_=obj['stocks'][code]
        i=f[2].index(k);x=f[3][i];bar=f[1][k]
        out.append(dict(code=code,market=b.factors.MARKETS[k[0]],name=names[k],rank=rank,
            close=close,score=stats[0] if stats else None,stop=stop,segment=bar[0],adjClose=bar[2],
            vol=float(x[40]),pivot=float(x[26])))
    return out

def step(acc,day,px,signal,combo,trio=False,*,caps=None,audit=None):
    """Use only the prior locked list, then resolve closing marks. No same-day reuse."""
    results=[];events=[]
    lots=acc['lots'];cash=acc['cash'];nav=acc['nav']
    if signal and signal['timely']:
        plans=[]
        if signal['allow']:
            if trio and signal.get('vGate'):plans.extend(('V',v) for v in signal['vcp'])
            plans.extend(('B',v) for v in signal['primary'])
        elif combo and signal['gate']:
            plans.extend(('R',v) for v in signal['watch'])
        room={'R':2-sum(p['extra'] for p in lots),'V':2-sum(p.get('vcp',False) for p in lots)}
        slot=min(nav*.1,cash/max(1,10-len(lots)))
        for role,item in plans:
            if len(lots)>=10:break
            if role!='B' and room[role]<=0:continue
            extra=role=='R'
            code=item['code'];p=px.get(identity(item))
            reason=None
            if any(l['code']==code for l in lots):reason='held'
            elif not p or p[0]!=item['segment'] or p[1]<=0 or p[5]<=0:reason='missing'
            elif p[1]>1.28*item['adjClose']:reason='gap'
            else:
                unit=p[5]*(1+SLIP)*(1+FEE)
                limit=min(slot,nav*caps.get(code,.1)) if caps else slot
                qty=math.floor(min(cash,limit)/unit)
                if qty<1:reason='cash'
            if reason:
                if audit is not None:audit['skip'].append([code,reason])
                if extra or role=="V":events.append([item['name'],reason])
                continue
            cost=qty*unit;cash-=cost
            if audit is not None:audit['buy'].append([code,item['name'],p[5],qty,round(cost)])
            lots.append(dict(code=code,name=item['name'],market=item['market'],segment=p[0],
                date=day,basis=p[1],opening=p[5],qty=qty,cost=cost,mark=1.,stop=item['stop'],
                age=0,pending=False,broken=False,extra=extra,vcp=role=="V"))
            if role!="B":room[role]-=1
    if audit is not None:audit['exposure']=1-cash/nav
    kept=[]
    for l in lots:
        p=px.get(identity(l));l['age']+=1
        l['broken'] |= not p or p[0]!=l['segment']
        principal=l['opening']*l['qty'];amt=None;close=None
        if l['broken']:
            if l['age']>=20:
                amt=principal*l['mark']*.70*(1-tax(day)-FEE-SLIP)
                acc['broken']+=1
        else:
            op,cl,hi,lo=(v/l['basis'] for v in p[1:5])
            price=None
            if not (hi==lo and hi<.72*l['mark']):
                if l.get('vcp'):
                    if l['age']>=5:price=cl
                elif l['extra']:price=cl
                elif l['pending']:price=op
                elif hi>=1.15-1e-10:price=max(op,1.15)
                elif l['age']>=20:price=cl
                elif cl<=1-l['stop']+1e-10:l['pending']=True
            l['mark']=cl
            if price is not None:
                amt=principal*price*(1-SLIP)*(1-FEE-tax(day))
                close=round(p[2]*p[5]/p[1])
        if amt is None:kept.append(l)
        else:
            cash+=amt;acc['exits']+=1
            if audit is not None:
                why=('broken' if l['broken'] else 'stop' if l['pending'] else
                     'target' if hi>=1.15-1e-10 else 'time')
                audit['sell'].append(dict(code=l['code'],name=l['name'],buy=l['date'],
                    qty=l['qty'],why=why,pnl=amt-l['cost'],net=amt/l['cost']-1))
            if l['extra'] or l.get('vcp'):
                results.append(dict(vcp=l.get('vcp',False),name=l['name'],code=l['code'],buy=l['date'],opening=l['opening'],
                    close=close,qty=l['qty'],pnl=round(amt-l['cost']),net=amt/l['cost']-1))
    value=cash+sum(l['opening']*l['qty']*l['mark'] for l in kept)
    if not math.isfinite(value) or value<=0 or cash<-.01 or len(kept)>10:raise ValueError('account')
    peak=max(acc['peak'],value)
    acc.update(nav=value,cash=cash,lots=kept,peak=peak,dd=min(acc['dd'],value/peak-1))
    return results,events

def settle(state,day,px):
    prior=state.pop('next',None)
    if prior and day!=prior['entry']:raise ValueError('calendar')
    step(state['base'],day,px,prior,False)
    results,events=step(state['combo'],day,px,prior,True)
    active=bool(prior and prior['timely'] and prior['gate'] and prior['watch'])
    state['days']+=1
    if not prior or not prior['timely']:state['missed']+=1
    if active:state['signals']+=1
    state['skipped']+=len(events)
    for r in results:
        state['trades']+=1;state['wins']+=int(r['net']>0);state['profit']+=r['pnl'];state['totalReturn']+=r['net']
    state['history'].append(dict(date=day,source=prior['date'] if prior else None,stamp=prior['stamp'] if prior else None,
        kind='late' if not prior or not prior['timely'] else 'signal' if active else 'base' if prior['allow'] else 'wait',
        candidates=[i['name'] for i in prior['watch']] if active else [],events=events,results=results,
        base=round(state['base']['nav']),combo=round(state['combo']['nav'])))
    if 'trio' in state:
        exits,skips=step(state['trio'],day,px,prior,True,True)
        v=[r for r in exits if r['vcp']]
        state['vTrades']+=len(v)
        state['vWins']+=sum(r['net']>0 for r in v)
        state['vProfit']+=sum(r['pnl'] for r in v)
        state['history'][-1].update(trio=round(state['trio']['nav']),vResults=v,
            vNames=[i['name'] for i in prior['vcp']] if prior and prior.get('vGate') and prior['timely'] else [],
            vSkipped=skips if prior and prior.get('vGate') else [],
            vBought=[l['name'] for l in state['trio']['lots'] if l.get('vcp') and l['date']==day])
    del state['history'][:-90]

def update(store,key,obj,scan=vcp_candidates):
    day=obj['date']
    stamps=sorted(m[1] for name in store.assets if (m:=re.fullmatch(PREFIX+r'(\d{8})-\d+-[a-f0-9]{64}\.es1',name)))
    if len(stamps)!=len(set(stamps)) or (stamps and stamps[-1]>day):raise ValueError('ledger conflict')
    state=new()
    if stamps:
        last=stamps[-1]
        state=json.loads(store.read(PREFIX+last,key)['book.json'])
        if state['version']!=VERSION or state['next']['date']!=last:raise ValueError('ledger date')
        if last==day:
            if 'trio' not in state:
                # Validate the upgrade without rewriting a previously frozen signal.
                scan(b.latest_frames(store,key,225)[0],obj)
                print('VCP_MIGRATION_CHECKED')
            return state
    due=b.posting.sessions_after(stamps[-1],day) if stamps else []
    frames,_,_=b.latest_frames(store,key,max(225,len(due)))
    if due and [f[0] for f,_ in frames[-len(due):]]!=due:raise ValueError('data gap')
    for f,_ in frames[len(frames)-len(due):]:settle(state,f[0],f[1])
    frame,table=frames[-1]
    candidates=scan(frames,obj)
    sig=signal(obj,frame,table,frames[-2][0],b.collect.today())
    sig.update(vcp=candidates,vGate=sig['weak'] and sig['above']*10>=7*sig['total'])
    if 'trio' not in state:
        state.update(trio=copy.deepcopy(state['combo']),vTrades=0,vWins=0,vProfit=0,
                     vStart=sig['entry'] if sig['timely'] else b.next_open(sig['entry']))
    state['next']=sig
    state.setdefault('start',sig['entry'] if sig['timely'] else b.next_open(sig['entry']))
    if len(store.assets)>=990:raise ValueError('capacity')
    store.write(PREFIX+day,key,{'book.json':b.encode(state)})
    return state

def attach_m(store,key,state):
    """Append a separate M and same-start B ledger to the encrypted feed only."""
    from functools import partial
    import m_candidates
    import m_paper
    frames = b.latest_frames(store,key,m_candidates.HISTORY,reader=partial(b.data.frame,bars=True))[0]
    def scan():
        result = m_candidates.scan(frames)
        if result['scanned'] <= 0:
            raise ValueError('no M coverage')
        return result
    journal = m_paper.update(store,key,state['next'],frames,scan)
    return dict(state,m=journal,version='engistock.forward.4' if 'comparison' in state else 'engistock.forward.3')


def sealed_report(store,key,state,public):
    # A new optional module cannot suppress the original paper feed.
    try:
        upgraded=attach_m(store,key,state)
        packet=scores.seal(upgraded,public,size=SIZE,aad=AAD)
        print('M_FORWARD_READY',state['next']['date'],flush=True)
        return upgraded['version'],packet
    except Exception as exc:
        print('M_FORWARD_UNAVAILABLE',type(exc).__name__,
              [(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)],flush=True)
        return state['version'],scores.seal(state,public,size=SIZE,aad=AAD)


def main():
    store=b.Draft();key=os.environ['KRX_TOKEN'].strip()
    obj=scores.create(store,key)
    state=update(store,key,obj)
    # The original rebound and VCP journal is immutable and remains usable
    # even if the optional model service fails. Never replay a missed signal.
    try:
        import four
        comparison=four.update(store,key,state['next'])
        state=dict(state,version='engistock.forward.2',comparison=comparison)
    except Exception as exc:
        print('FOUR_UNAVAILABLE',type(exc).__name__,
              [(Path(t.filename).name,t.lineno) for t in traceback.extract_tb(exc.__traceback__)],flush=True)
    public=b.serialization.load_pem_public_key((b.ROOT/'b_web_public.pem').read_bytes())
    fp=hashlib.sha256(public.public_bytes(b.serialization.Encoding.DER,b.serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()
    version,packet=sealed_report(store,key,state,public)
    Path(os.environ['B_OUTPUT']).write_bytes(b.encode(dict(version=version,date=obj['date'],recipient=fp,packet=packet)))
    print('FORWARD_READY',obj['date'],state['days'],flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('FORWARD_FAILED',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
