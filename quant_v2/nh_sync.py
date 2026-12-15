"""Join the encrypted Namuh daily session to the feature pipeline, oldest missing date first."""
import csv
import io
import json
import os
from pathlib import Path
import sys
import traceback
from collections import Counter
import archive
import clean
import collect
import nh_pair as pair
import nh_plug
import nh_sources
import panel
import posting
from vault import Draft

START='20261214'
LABEL='namuh_daily_v1_'


def dump(x):
    return json.dumps(x,separators=(',',':'),allow_nan=False,sort_keys=True).encode()


def choose(tail,target,assets):
    last=tail[-1][len(panel.DAILY):] if tail else archive.END
    days=posting.sessions_after(archive.END,target)
    complete={n.split('-')[0][len(LABEL):] for n in assets if n.startswith(LABEL) and n.endswith('.es1')}
    return next((d for d in days if d>last or (d>=START and d not in complete)),target)


def plan(folder,store,key,now):
    _,_,past,tail=panel.chain(store,panel.baseline())
    if len(past)!=len(panel.baseline()):
        raise ValueError('baseline')
    through=posting.target(now)
    day=choose(tail,through,store.assets)
    if day<START:
        raise ValueError('before daily start')
    cache=store.read(LABEL+day,key)
    sealed=bool(cache)
    if not cache:
        cache=store.read(pair.PREFIX+day,key)
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    if cache:
        obj=json.loads(cache['pair.json'])
        if obj['day']!=day:
            raise ValueError('cache date')
        (folder/'pair.json').write_bytes(cache['pair.json'])
    print('PAIR_PLAN',day,through,'verified',int(sealed),'cached',int(bool(cache)),flush=True)
    (folder/'plan.json').write_bytes(dump(dict(day=day,target='' if sealed else day,through=through)))


def tables(obj,day):
    data=obj['data']
    if obj['day']!=day or not nh_plug.DAY.fullmatch(day):
        raise ValueError('session')
    groups={m:[] for m in collect.MARKETS}
    audit=Counter()
    buf=io.StringIO()
    writer=csv.writer(buf,lineterminator='\n')
    writer.writerow(['ticker','date',*pair.FIELDS])
    for code,r in sorted(data.items()):
        market,name,halted=r['item']
        if market not in groups or not name or not nh_plug.CODE.fullmatch(code):
            raise ValueError('identity')
        price=r.get('price')
        f=r.get('flow')
        if not price:
            audit['bar_missing']+=1
            continue
        if (price['ISU_CD']!=code or price['BAS_DD']!=day or price['ISU_NM']!=name):
            raise ValueError('mismatched identity')
        row=collect.parse(day,market,[price])[0]
        if row[-1]=='CHECK' or (not row[-1] and clean.reference_price(price,row[7]) is None):
            raise ValueError('invalid price')
        groups[market].append(price)
        if not price['ACC_TRDVOL']:
            audit['not_traded']+=1
            continue
        if not f or f[0]<=0:
            audit['missing_flow']+=1
            continue
        if len(f)!=4 or any(type(v)!=int or abs(v)>10**16 for v in f):
            raise ValueError('flow')
        audit['different_volume']+=int(f[0]!=price['ACC_TRDVOL'])
        audit['paired']+=1
        audit[market+'_paired']+=1
        writer.writerow([code,day,*f])
    quotes=dict(day=day,provider='NH_PLUG',market='KRX',session='regular',markets=groups)
    return quotes,buf.getvalue().encode(),audit


def synchronize(folder,store,key):
    plan_data=json.loads((folder/'plan.json').read_bytes())
    day=plan_data['day']
    obj=json.loads((folder/'pair.json').read_bytes())
    data=obj['data']
    counts,errors=pair.summarize(data)
    print('PAIR_SUMMARY',day,len(data),dict(counts),dict(errors),flush=True)
    quotes,flows,audit=tables(obj,day)
    print('PAIR_VALIDATION',day,dict(audit),flush=True)
    if min(counts[m] for m in collect.MARKETS)<300:
        raise ValueError('universe')
    if audit['bar_missing'] or audit['missing_flow'] or not audit['paired']:
        prev=store.read(pair.PREFIX+day,key)
        if not prev or json.loads(prev['pair.json'])['data']!=data:
            if len(store.assets)>=990:
                raise ValueError('archive capacity')
            store.write(pair.PREFIX+day,key,{'pair.json':dump(obj)})
        raise ValueError('coverage')
    (folder/'quotes.json').write_bytes(dump(quotes))
    names,fp,history,tail=panel.chain(store,panel.baseline())
    chain=history+tail
    index=chain.index(panel.DAILY+day) if panel.DAILY+day in chain else len(chain)
    previous=chain[index-1]
    _,state=panel.load_bundle(store,key,previous,fp,names[chain[index-2]] if index>=2 else '')
    if posting.sessions_after(state['day'],day)!=[day]:
        raise ValueError('gap')
    groups=nh_sources.read_candidate(folder,day,state)
    if not groups or panel.pair_status(groups,state)!='OK':
        raise ValueError('panel continuity')
    if index<len(chain) and day==START:
        # An existing immutable day provides a comparison only. It never fills gaps.
        prior=panel.batches_from(store.read(panel.DAILY+day,key),day)
        nh_sources.check_overlap(day,groups,prior)
        report=Counter()
        seen=set()
        traded=set()
        for m in collect.MARKETS:
            for row in collect.parse(day,m,prior[m]):
                seen.add(row[2])
                if row[-1]:
                    continue
                traded.add(row[2])
                r=data.get(row[2])
                report['traded']+=1
                if r and r.get('flow') and r.get('price'):
                    v=r['flow'][0]
                    report['matched']+=1
                    report['investor_equal']+=int(v==row[8])
                    report['close_equal']+=int(r['price']['TDD_CLSPRC']==row[7])
                    report['investor_higher']+=int(v>r['price']['ACC_TRDVOL'])
        for code,r in data.items():
            if r.get('price',{}).get('ACC_TRDVOL') and code not in traded:
                report['extra_not_listed' if code not in seen else 'extra_without_trade']+=1
        print('PAIR_CONTROL',day,dict(report),flush=True)
    blob={'pair.json':dump(obj),'flow.csv':flows,'coverage.json':dump(dict(day=day,**audit))}
    old=store.read(LABEL+day,key)
    if old and old!=blob:
        raise ValueError('immutable')
    if not old:
        if len(store.assets)>=990:
            raise ValueError('archive capacity')
        store.write(LABEL+day,key,blob)
    print('PAIR_VERIFIED',day,'restored' if old else 'new',len(data),audit['paired'],flush=True)


def confirm(folder,store,key,now):
    day=posting.target(now)
    _,_,_,tail=panel.chain(store,panel.baseline())
    if not tail or tail[-1]!=panel.DAILY+day or choose(tail,day,store.assets)!=day:
        raise ValueError('not current')
    saved=store.read(LABEL+day,key)
    audit=json.loads(saved['coverage.json'])
    if audit['day']!=day or len(saved['flow.csv'].splitlines())-1!=audit['paired']:
        raise ValueError('investors')
    print('PAIR_CURRENT',day,'both markets',audit['paired'],flush=True)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a',encoding='utf-8') as handle:
            handle.write(f"### 나무 PLUG 일봉·수급 · {day}\n\n")
            handle.write(f"- 체결 종목 {audit['paired']:,}개 · 무거래 {audit.get('not_traded',0):,}개\n")
            handle.write(f"- 코스피 {audit['KOSPI_paired']:,}개 · 코스닥 {audit['KOSDAQ_paired']:,}개 수급 확인\n")
            handle.write("- 수급의 누적 거래량과 정규장 거래량을 구분해 저장했습니다.\n")
    return audit


if __name__=='__main__':
    os.umask(0o077)
    try:
        folder=Path(os.environ['NH_STAGE'])
        key=os.environ['KRX_TOKEN'].strip()
        if not key:
            raise ValueError('empty key')
        store=Draft()
        job=sys.argv[1]
        if job=='plan':
            plan(folder,store,key,collect.today())
        elif job=='join':
            synchronize(folder,store,key)
        elif job=='confirm':
            confirm(folder,store,key,collect.today())
        else:
            raise ValueError('mode')
    except Exception as exc:
        print('PAIR_STOP',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
