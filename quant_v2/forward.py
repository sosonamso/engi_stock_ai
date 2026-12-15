"""Append-only pre-open shadow accounts. No broker access, orders or user trades."""
import hashlib,json,math,os,re,traceback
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

def step(acc,day,px,signal,combo):
    """Use only the prior locked list, then resolve closing marks. No same-day reuse."""
    results=[];events=[]
    lots=acc['lots'];cash=acc['cash'];nav=acc['nav']
    if signal and signal['timely']:
        extra=not signal['allow']
        orders=signal['primary'] if not extra else signal['watch'] if combo and signal['gate'] else []
        room=2-sum(p['extra'] for p in lots)
        slot=min(nav*.1,cash/max(1,10-len(lots)))
        for item in orders:
            if len(lots)>=10 or (extra and room<=0):break
            code=item['code'];p=px.get(identity(item))
            reason=None
            if any(l['code']==code for l in lots):reason='held'
            elif not p or p[0]!=item['segment'] or p[1]<=0 or p[5]<=0:reason='missing'
            elif p[1]>1.28*item['adjClose']:reason='gap'
            else:
                unit=p[5]*(1+SLIP)*(1+FEE)
                qty=math.floor(min(cash,slot)/unit)
                if qty<1:reason='cash'
            if reason:
                if extra:events.append([item['name'],reason])
                continue
            cost=qty*unit;cash-=cost
            lots.append(dict(code=code,name=item['name'],market=item['market'],segment=p[0],
                date=day,basis=p[1],opening=p[5],qty=qty,cost=cost,mark=1.,stop=item['stop'],
                age=0,pending=False,broken=False,extra=extra))
            if extra:room-=1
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
                if l['extra']:price=cl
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
            if l['extra']:
                results.append(dict(name=l['name'],code=l['code'],buy=l['date'],opening=l['opening'],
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
    del state['history'][:-90]

def update(store,key,obj):
    day=obj['date']
    stamps=sorted(m[1] for name in store.assets if (m:=re.fullmatch(PREFIX+r'(\d{8})-\d+-[a-f0-9]{64}\.es1',name)))
    if len(stamps)!=len(set(stamps)) or (stamps and stamps[-1]>day):raise ValueError('ledger conflict')
    state=new()
    if stamps:
        last=stamps[-1]
        state=json.loads(store.read(PREFIX+last,key)['book.json'])
        if state['version']!=VERSION or state['next']['date']!=last:raise ValueError('ledger date')
        if last==day:return state
    due=b.posting.sessions_after(stamps[-1],day) if stamps else []
    frames,_,_=b.latest_frames(store,key,max(2,len(due)))
    if due and [f[0] for f,_ in frames[-len(due):]]!=due:raise ValueError('data gap')
    for f,_ in frames[len(frames)-len(due):]:settle(state,f[0],f[1])
    frame,table=frames[-1]
    sig=signal(obj,frame,table,frames[-2][0],b.collect.today())
    state['next']=sig
    state.setdefault('start',sig['entry'] if sig['timely'] else b.next_open(sig['entry']))
    if len(store.assets)>=990:raise ValueError('capacity')
    store.write(PREFIX+day,key,{'book.json':b.encode(state)})
    return state

def main():
    store=b.Draft();key=os.environ['KRX_TOKEN'].strip()
    obj=scores.create(store,key)
    state=update(store,key,obj)
    public=b.serialization.load_pem_public_key((b.ROOT/'b_web_public.pem').read_bytes())
    fp=hashlib.sha256(public.public_bytes(b.serialization.Encoding.DER,b.serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()
    packet=scores.seal(state,public,size=SIZE,aad=AAD)
    Path(os.environ['B_OUTPUT']).write_bytes(b.encode(dict(version=VERSION,date=obj['date'],recipient=fp,packet=packet)))
    print('FORWARD_READY',obj['date'],state['days'],flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('FORWARD_FAILED',type(exc).__name__,[t.lineno for t in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
