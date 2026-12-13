"""Single bounded historical backfill. Re-read each encrypted quarter before counting it."""
import collections
import datetime as dt
import http.client
import json
import os
import sys
import time
import collect
from vault import Draft

START, END = '20100104', '20261211'
LIMIT = 40  # follow-up run: never repeat a bulk download on the same day


class Feed:
    def __init__(self, key):
        self.key = key
        self.n = 0
        self.last = 0
        self.conn = http.client.HTTPSConnection("data-dbg.krx.co.kr", timeout=35)

    def get(self, d, m):
        endpoint = '/svc/apis/sto/' + collect.MARKETS[m] + '?basDd=' + d
        for attempt in range(3):
            if self.n >= LIMIT:
                raise RuntimeError("budget")
            time.sleep(max(0, self.last + 0.45 - time.monotonic()))
            self.last = time.monotonic()
            self.n += 1
            try:
                self.conn.request('GET', endpoint, headers={'AUTH_KEY': self.key, 'Accept':'application/json'})
                r = self.conn.getresponse()
                body = r.read()
                if r.status in (401,403,429):
                    print('KRX_DENIED', r.status, flush=True)
                    raise RuntimeError("denied")
                if r.status != 200:
                    print("KRX_HTTP",r.status,flush=True)
                    raise OSError()
                ob = json.loads(body.decode('utf-8-sig'))
                if 'OutBlock_1' not in ob:
                    print('KRX_NONDATA_RESPONSE',flush=True)
                    raise RuntimeError('service')
                return body
            except (OSError, http.client.HTTPException, ValueError):
                self.conn.close()
                if attempt == 2:
                    raise
                time.sleep(4*(attempt+1))


def inspect_day(body, day, market):
    raw = collect.decode(body)
    rows = collect.parse(day, market, raw)
    n = len(rows)
    if n and n < 300:
        raise ValueError('short response')
    return n, sum(row[-1]=='CHECK' for row in rows), sum(row[-1]=='NO_VOLUME' for row in rows)


def quarter(d):
    return d[:4]+'Q'+str((int(d[4:6])-1)//3+1)


def run(store, feed, secret, verify=False, start=START, end=END):
    groups = collections.defaultdict(list)
    for d in collect.dates(start,end):
        groups[quarter(d)].append(d)
    totals = collections.Counter()
    missing = []
    for label, days in groups.items():
        saved = store.read(label, secret)
        before = len(saved)
        print('START',label,'restored',before,flush=True)
        stats = collections.Counter()
        changed = False
        try:
            for day in days:
                present = 0
                for market in collect.MARKETS:
                    path = f'{day}_{market}.json'
                    if path not in saved:
                        if verify:
                            missing.append((day,market))
                            continue
                        body = feed.get(day,market)
                        try:
                            values = inspect_day(body,day,market)
                        except Exception:
                            print('INVALID',day,market,flush=True)
                            raise
                        if not values[0] and day not in collect.CLOSED:
                            body = feed.get(day,market)
                            values = inspect_day(body,day,market)
                            if not values[0]:
                                missing.append((day,market))
                                continue
                        saved[path] = body
                        changed = True
                    else:
                        values = inspect_day(saved[path],day,market)
                    n, bad, idle = values
                    if n:
                        present += 1
                        stats[market] += n
                        stats['CHECK'] += bad
                        stats['IDLE'] += idle
                    elif day not in collect.CLOSED:
                        missing.append((day,market))
                if present == 1:
                    missing.append((day,'one-sided'))
                if present == 2:
                    stats['days'] += 1
                if len(missing)>12 and not verify:
                    raise RuntimeError('repeated empty')
        finally:
            if changed:
                store.write(label,secret,saved)
        print('VERIFIED',label,dict(stats),'files',len(saved),'calls',feed.n,flush=True)
        totals.update(stats)
    print('TOTAL',dict(totals),'missing',len(missing),missing[:40],'calls',feed.n,flush=True)
    return int(bool(missing))


if __name__ == '__main__':
    try:
        only = '--verify' in sys.argv
        secret = os.environ['KRX_TOKEN'].strip()
        if not secret:
            raise ValueError('missing key')
        sys.exit(run(Draft(create=not only), Feed(secret), secret, verify=only))
    except Exception as error:
        print('STOP',type(error).__name__,flush=True)
        sys.exit(1)
