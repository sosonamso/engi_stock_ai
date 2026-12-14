"""Point-in-time TOP 10 records. No portfolio or execution assumptions."""
import json
import math
import re

import collect
import factors
import posting

VERSION = 'engistock.b.2'
AAD = b'EngiStock/KR/B/2'
SIZE = 262144
WINDOW = 60
TERMS = (1, 3, 5, 10, 20)
PREFIX = 'btrack2_'
ASSET = re.compile(r'^btrack2_(\d{8})-\d+-[a-f0-9]{64}\.es1$')


def identity(s):
    return factors.MARKETS.index(s['market']), s['code'].encode('ascii')


def move(p, base):
    if not math.isfinite(base) or base <= 0 or not math.isfinite(p) or p <= 0:
        raise ValueError('invalid holding price')
    return round(p / base - 1, 10)


def append(days, row, prices, clock):
    """Only fill observations due on this session. Keep the original ordering forever."""
    if days and row['date'] != days[-1]['entry']:
        raise ValueError('nonconsecutive signals')
    if len(row['stocks']) != 10 or len(set(map(identity, row['stocks']))) != 10:
        raise ValueError('top ten coverage')
    if any(not prices.get(identity(s)) for s in row['stocks']):
        raise ValueError('missing signal quote')
    previous = {identity(s): i for i, s in enumerate(days[-1]['stocks'], 1)} if days else {}
    for age, past in enumerate(reversed(days[-TERMS[-1]:]), 1):
        for s in past['stocks']:
            px = prices.get(identity(s))
            if not px or px[0] != s['_segment']:
                s['_broken'] = True
            if age == 1 and not s['_broken']:
                s['_basis'] = px[1]  # Adjusted open, same basis as future closes
                s['opening'] = px[5]  # Quoted open, in won
            if age in TERMS:
                i = TERMS.index(age)
                if s['returns'][i] is not None:
                    raise ValueError('duplicate mark')
                s['returns'][i] = 'missing' if s['_broken'] else move(px[2], s['_basis'])
    for s in row['stocks']:
        k = identity(s)
        s.update(previous=previous.get(k, 0), opening=None, returns=[None]*len(TERMS),
                 _segment=prices[k][0], _broken=False)
    # Backfill must never be presented as a previously visible pre-open signal.
    local = clock.astimezone(collect.KST)
    row['timely'] = row['date']+'1530' <= local.strftime('%Y%m%d%H%M') < row['entry']+'0900'
    days.append(row)
    del days[:-WINDOW]


def public_days(days):
    if len(days) != WINDOW:
        raise ValueError('incomplete window')
    output = []
    for age, d in enumerate(reversed(days)):
        day = {k: d[k] for k in ('date', 'entry', 'allow', 'above', 'total', 'timely')}
        day['stocks'] = []
        for s in d['stocks']:
            if any((v is None) != (age < t) for v, t in zip(s['returns'], TERMS, strict=True)):
                raise ValueError('mark maturity')
            day['stocks'].append({k: s[k] for k in (
                'name','code','market','close','change','week','month','stop','previous','opening','returns')})
        output.append(day)
    return output[::-1]


def restore(store, secret, source, target):
    stamps = sorted(m[1] for name in store.assets if (m := ASSET.fullmatch(name)))
    if not stamps:
        return [], WINDOW+1, None
    last = stamps[-1]
    if last not in source or last > target or len(set(stamps)) != len(stamps):
        raise ValueError('tracking history conflict')
    obj = json.loads(store.read(PREFIX+last, secret)['track.json'])
    if (obj['version'] != VERSION or obj['source'] != source[last] or
            len(obj['days']) != WINDOW or obj['days'][-1]['date'] != last):
        raise ValueError('inconsistent tracking history')
    count = 0 if target == last else len(posting.sessions_after(last, target))
    return obj['days'], count, obj['generated']


def save(store, secret, source, days, generated):
    if len(store.assets) >= 990:
        raise ValueError('archive capacity')
    last = days[-1]['date']
    payload = dict(version=VERSION, source=source[last], generated=generated, days=days)
    store.write(PREFIX+last, secret, {'track.json':json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()})
