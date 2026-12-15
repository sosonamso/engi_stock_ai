"""Select one complete source for both markets. Never persist a partially merged day."""
import copy
import json
import os
import sys
from pathlib import Path

import archive
import clean
import collect
import posting

KRX_END='20270129'


def prepare(folder):
    import panel
    from vault import Draft
    # Inspect the encrypted archive catalog without the decryption or broker keys.
    store=Draft()
    groups=panel.baseline()
    _,_,prior,daily=panel.chain(store,groups)
    if len(prior)!=len(groups):
        raise ValueError('baseline missing')
    last=daily[-1][len(panel.DAILY):] if daily else archive.END
    now=collect.today()
    target=posting.target(now)
    missing=posting.sessions_after(last,target) if last<target else []
    # Catch up earlier gaps with the dated KRX source when possible. Once KRX
    # closes, use the oldest outstanding date first. No breaks in the panel.
    day=(missing[-1] if now.strftime('%Y%m%d')<=KRX_END else missing[0]) if missing else ''
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    (folder/'plan.json').write_text(json.dumps(dict(target=day,through=target)))
    print('DAILY_PLAN',last,target,'outstanding',len(missing),flush=True)


def read_candidate(folder,day,state):
    path=folder/'quotes.json'
    if not path.is_file():
        return None
    obj=json.loads(path.read_text(encoding='utf8'))
    if obj['day']!=day:
        return None
    if (obj['provider'],obj['market'],obj['session'])!=('NH_PLUG','KRX','regular'):
        raise ValueError('source')
    batches=obj['markets']
    if set(batches)!=set(collect.MARKETS):
        raise ValueError('markets')
    codes=set()
    same_shares=observed=0
    for m,rows in batches.items():
        prev=state['recent'][m]
        seen=0
        for parsed,raw in zip(collect.parse(day,m,rows),rows):
            code=parsed[2]
            if code in codes or parsed[-1]=='CHECK' or not parsed[3].strip():
                raise ValueError('invalid bar')
            codes.add(code)
            old=state['active'].get(m+'/'+code)
            if old:
                seen+=1
            if parsed[-1]!='NO_VOLUME':
                if clean.reference_price(raw,parsed[7]) is None:
                    raise ValueError('reference')
                if old and old.get('shares') and parsed[11]:
                    observed+=1
                    same_shares+=abs(parsed[11]/old['shares']-1)<.02
        if seen<.99*prev or len(rows)>1.03*prev:
            raise ValueError('universe')
    if observed and same_shares<.95*observed:
        raise ValueError('share units')
    # Dry run the exact classification and continuity rules before advancing the chain.
    _,_,trial=clean.advance(copy.deepcopy(state),day,batches)
    if (trial.get('CHECK',0) or trial.get('NO_VOLUME',0)>.15*trial['rows'] or
        trial.get('BASIS_CHANGE',0)>.03*trial['rows'] or
        trial.get('eligible',0)<.8*state['recent'].get('eligible',0)):
        raise ValueError('continuity')
    return batches


def check_overlap(day,nh,krx):
    """Count agreement on actual KRX trades. No names or prices in logs."""
    match=total=volume=0
    for market in collect.MARKETS:
        bars={row[2]:row for row in collect.parse(day,market,nh[market])}
        for row in collect.parse(day,market,krx[market]):
            if row[-1]:
                continue
            total+=1
            other=bars.get(row[2])
            if other and not other[-1]:
                match+=int(other[4:8]==row[4:8])
                volume+=int(other[8]==row[8])
    print('NH_CROSSCHECK',day,'traded',total,'OHLC_equal',match,'volume_equal',volume,flush=True)
    return total>0 and match>=.999*total and volume>=.98*total


def choose(folder,day,state,feed,now,pair_status):
    try:
        nh=read_candidate(folder,day,state)
    except (OSError,ValueError,KeyError,AttributeError,TypeError,ArithmeticError):
        nh=None
        print('::warning::NH_REJECTED',day,flush=True)
    raw=krx=None
    backup=(os.getenv('NAMUH_ONLY')!='1' and now.astimezone(collect.KST).strftime('%Y%m%d')<=KRX_END)
    if backup:
        try:
            raw={f'{day}_{m}.json':feed.get(day,m) for m in collect.MARKETS}
            pair={m:collect.decode(raw[f'{day}_{m}.json']) for m in collect.MARKETS}
            if set(pair)==set(collect.MARKETS) and pair_status(pair,state)=='OK':
                for market,rows in pair.items():
                    collect.parse(day,market,rows)
                krx=pair
        except Exception as exc:
            print('::warning::KRX_BACKUP_UNAVAILABLE',type(exc).__name__,flush=True)
    if nh and krx and not check_overlap(day,nh,krx):
        print('::warning::NH_PRICE_MISMATCH',day,flush=True)
        nh=None
    if nh:
        data={f'{day}_{m}.json':json.dumps({'OutBlock_1':rows},ensure_ascii=False,
                                           allow_nan=False).encode() for m,rows in nh.items()}
        src='NH_PLUG'
        pair=nh
    elif krx:
        data,src,pair=raw,'KRX_FALLBACK',krx
        print('::warning::NH_NOT_USED',day,flush=True)
    else:
        return {},{m:[] for m in collect.MARKETS},'WAITING'
    data['source.json']=json.dumps(dict(date=day,source=src,checked=bool(nh and krx))).encode()
    print('DAILY_SOURCE',day,src,flush=True)
    return data,pair,src


if __name__=='__main__':
    try:
        prepare(Path(os.environ['NH_STAGE']))
    except Exception as exc:
        print('DAILY_PLAN_FAILED',type(exc).__name__,flush=True)
        sys.exit(1)
