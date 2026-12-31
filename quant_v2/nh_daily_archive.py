"""Point-in-time KRX regular-session strength backfill. Only aggregate health is logged."""
import sys,os
from pathlib import Path
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import json, tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import nh_daily_window as window
import nh_plug as nh
import posting,collect

# First date of positive strength for the six long-history controls. Retain
# positives even before that boundary if the provider reports them.
FIRST='20220401'
LAST='20261230'
LABEL='namuh_strength_v1_'+LAST
STATES={'observed','zero','inactive','invalid','conflict','missing'}

def one(q,code):
    rows={};seen=set();cursor=None
    for _ in range(4):
        block,cursor,state=window.request(q,code,999,cursor)
        part=window.parse(block,LAST)
        if not part:
            return rows,'empty' if not rows else ('end' if state=='end' else state)
        if not part.keys()-rows.keys():return rows,'repeat'
        for d,v in part.items():
            if d in rows and rows[d]!=v:rows[d]={'status':'conflict'}
            else:rows[d]=v
        if min(rows)<=FIRST:return rows,'range'
        if not cursor:return rows,state
        if cursor['cts'] in seen:return rows,'repeat'
        seen.add(cursor['cts'])
    return rows,'limit'

def encode(item,pair):
    rows,state=pair
    records=[[day,v['status'],v.get('raw',''),v.get('value','')] for day,v in sorted(rows.items())
             if day>=FIRST or v['status']=='observed']
    return dict(market=item[0],state=state,rows=records,
                prior_checked=sum(d<FIRST for d in rows))

def scan(folder):
    if posting.target(collect.today())<LAST:raise ValueError('date')
    codes=nh.roster()
    q=nh.Quotes()
    def load(c):
        try:
            return encode(codes[c],one(q,c))
        except (nh.Unavailable,ValueError,TypeError,OSError,AttributeError):
            return encode(codes[c],({},'unavailable'))
    data={}
    with ThreadPoolExecutor(max_workers=5) as pool:
        todo=sorted(codes)
        for i in range(0,len(todo),125):
            batch=todo[i:i+125]
            data.update(zip(batch,pool.map(load,batch)))
            print('DEPTH_PROGRESS',len(data),q.count,flush=True)
        bad=[c for c,v in data.items() if v['state'] not in ('range','end') or not v['rows']]
        if 0<len(bad)<=300:
            for c,res in zip(bad,pool.map(load,bad)):
                old=data[c]
                if len(res['rows'])>=len(old['rows']) and res['rows']:data[c]=res
    print('DEPTH_CALLS',q.count,flush=True)
    # The private file contains dates, regular-session strength, and availability only.
    obj=dict(schema=1,market='KRX',regular='Y',end=LAST,data=data)
    with (folder/'daily.json').open('x') as f:json.dump(obj,f,separators=(',',':'),allow_nan=False)

def verify(obj):
    if (obj['schema'],obj['market'],obj['regular'],obj['end'])!=(1,'KRX','Y',LAST):raise ValueError('scope')
    data=obj['data']
    statuses=Counter(); dates=Counter(); seen=Counter(); markets=Counter(); states=Counter()
    prior=0; early=0; positive=0; full=0; start=0; total=0; distinct=0
    for code,v in data.items():
        if not nh.CODE.fullmatch(code) or v['market'] not in ('KOSPI','KOSDAQ'):raise ValueError('identity')
        if v['state'] not in ('end','range','repeat','empty','limit','unavailable','no_key','rejected'):raise ValueError('state')
        markets[v['market']]+=1;states[v['state']]+=1
        prior+=v['prior_checked']
        prev='';usable=set();values=set()
        for d,s,raw,y in v['rows']:
            if not (len(d)==8 and d.isdigit() and prev<d<=LAST and s in STATES):raise ValueError('row')
            prev=d;statuses[s]+=1;seen[d]+=1;total+=1
            if s=='observed':
                if not raw or not 0<float(y)<1e40:raise ValueError('observed')
                dates[d]+=1;usable.add(d);values.add(y)
                early+=d<FIRST
        positive+=bool(usable);full+=len(usable)==1162;start+=FIRST in usable;distinct+=len(values)>1
    print('DEPTH_ROSTER',len(data),dict(markets),'states',dict(states),'prior_bars',prior,'before_start',early,flush=True)
    print('DEPTH_COUNTS',total,dict(statuses),'symbols',positive,'varying',distinct,'full',full,'at_start',start,flush=True)
    print('DEPTH_RANGE',min(dates,default='-'),max(dates,default='-'),'sessions',len(dates),'recent',dates[LAST],
          'first_session',dates[FIRST],flush=True)
    return min(markets['KOSPI'],markets['KOSDAQ'])>=300 and positive>=2000 and len(dates)>=1162 and dates[LAST]>=2000

def save(folder):
    from vault import Draft
    raw=(folder/'daily.json').read_bytes()
    ok=verify(json.loads(raw))
    key=os.environ['KRX_TOKEN'].strip()
    if not key:raise ValueError('storage')
    store=Draft()
    if len(store.assets)>=990:raise ValueError('capacity')
    label=LABEL if ok else 'partial_'+LABEL
    blob={'daily.json':raw}
    old=store.read(label,key)
    if old and old!=blob:raise ValueError('immutable')
    if not old:store.write(label,key,blob)
    print('DEPTH_RESTORED',LAST,'verified' if ok else 'partial',flush=True)
    if not ok:raise ValueError('coverage')

if __name__=='__main__':
    os.umask(0o077)
    try:
        path=Path(os.environ['RUNNER_TEMP'])/'namuh-daily-only'
        if sys.argv[1]=='scan':
            path.mkdir(mode=0o700)
            scan(path)
        elif sys.argv[1]=='save':save(path)
        else:raise ValueError('mode')
    except Exception as exc:
        print('DEPTH_FAILED',type(exc).__name__,flush=True)
        sys.exit(1)
