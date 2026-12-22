"""Independent M and same-start B shadow accounts. No real trades or orders."""
import copy
import datetime as dt
import hashlib
import json
import math
import re

import forward
from forward import b

PREFIX = 'mforward1_'
VERSION = 'engistock.mforward.1'
WINDOW = 45


def opening():
    return dict(forward.account(), bought=0, wins=0, gain=0., loss=0., net=0.,
                realized=0., targets=0)


def new():
    return dict(version=VERSION, capital=forward.START, days=0, missed=0, history=[],
                account=opening(), base=opening())


def _bar(p):
    return (p and len(p) >= 9 and all(math.isfinite(v) and v > 0 for v in p[1:9])
            and p[7] <= min(p[5], p[8]) <= max(p[5], p[8]) <= p[6])


def _continuous(p, segment, factor):
    return (_bar(p) and p[0] == segment and
            abs((p[5] / p[1]) / factor - 1) <= 1e-6)


def lock(sig, output, frames, clock):
    """Freeze an independent M list and a copy of the already decided B list."""
    day, entry = sig['date'], sig['entry']
    if (entry != b.next_open(day) or b.posting.target(clock) != day or
            output['date'] != day or frames[-1][0][0] != day or
            sig['allow'] != (2 * sig['above'] >= sig['total']) or
            len(output['items']) > 10):
        raise ValueError('M decision mismatch')
    stamp = clock.astimezone(b.collect.KST).strftime('%Y%m%d%H%M%S')
    timely = bool(sig['timely'] and day + '153000' <= sig['stamp'] <= stamp < entry + '090000')
    # Check the frozen B shortlist against this exact raw-price chart snapshot.
    for item in sig['primary']:
        p = frames[-1][0][1].get(forward.identity(item))
        if (not _bar(p) or p[0] != item['segment'] or p[8] != item['close']
                or p[2] != item['adjClose']):
            raise ValueError('B quote mismatch')
    seed = {}
    for item in output['items']:
        code = item['code']
        key = forward.identity(item)
        latest = frames[-1][0][1].get(key)
        if (code in seed or not _bar(latest) or item['segment'] != latest[0] or
                item['close'] != latest[8] or item['adjClose'] != latest[2]):
            raise ValueError('M quote mismatch')
        # The first target may already arrive on entry day. Freeze the preceding
        # 59 closes now so that later runs never have to reconstruct that signal.
        factor = latest[5] / latest[1]
        history = [frame[1].get(key) for frame, _ in frames[-59:]]
        valid = len(history) == 59 and all(_continuous(p, latest[0], factor) for p in history)
        seed[code] = dict(factor=factor, closes=[p[8] for p in history] if valid else [])
    return dict(copy.deepcopy(output), date=day, entry=entry, stamp=stamp, timely=timely,
                allow=sig['allow'], primary=copy.deepcopy(sig['primary']), seed=seed)


def _finish(acc, net):
    acc['net'] += net
    acc['wins'] += int(net > 0)
    acc['gain' if net > 0 else 'loss'] += net


def _sell(acc, lot, day, qty, price, why, row):
    """Realize each cash flow. Count a trade only once, after its final fill."""
    if not 0 < qty <= lot['qty'] or not math.isfinite(price) or price <= 0:
        raise ValueError('M sale amount')
    proceeds = price * qty * (1 - forward.SLIP) * (1 - forward.FEE - forward.tax(day))
    pnl = proceeds - lot['cost'] * qty / lot['initial']
    acc['cash'] += proceeds
    acc['realized'] += pnl
    lot['paid'] += proceeds
    lot['qty'] -= qty
    row['sell'].append(dict(code=lot['code'], name=lot['name'], qty=qty, price=price,
                            why=why, pnl=round(pnl)))
    if not lot['qty']:
        acc['exits'] += 1
        _finish(acc, lot['paid'] / lot['cost'] - 1)


def _buy(acc, day, px, prior, row):
    # Size only against cash and NAV known before this session's exits.
    lots = acc['lots']
    slot = min(.1 * acc['nav'], acc['cash'] / max(1, 10 - len(lots)))
    for item in prior['items']:
        code = item['code']
        p = px.get(forward.identity(item))
        seed = prior['seed'][code]
        if any(lot['code'] == code for lot in lots):
            reason = 'held'
        elif len(lots) >= 10:
            reason = 'full'
        elif not seed['closes'] or not _continuous(p, item['segment'], seed['factor']):
            reason = 'missing'
        elif p[5] * 100 <= item['close'] * 72 or p[5] * 100 > item['close'] * 128:
            reason = 'gap'
        else:
            unit = p[5] * (1 + forward.SLIP) * (1 + forward.FEE)
            qty = math.floor(min(slot, acc['cash']) / unit)
            if qty > 0:
                cost = qty * unit
                acc['cash'] -= cost
                acc['bought'] += 1
                lots.append(dict(code=code, name=item['name'], market=item['market'],
                                 segment=p[0], factor=seed['factor'], date=day,
                                 opening=p[5], initial=qty, qty=qty, cost=cost, paid=0.,
                                 mark=1., age=0, touch=0, weak=False, pending='',
                                 broken=False, closes=seed['closes'][:]))
                row['buy'].append([code, item['name'], p[5], qty])
                continue
            reason = 'cash'
        row['skip'].append([code, reason])


def _mark(acc, lot, day, px, row):
    lot['age'] += 1
    age, opening = lot['age'], lot['opening']
    p = px.get(forward.identity(lot))
    if lot['broken'] or not _continuous(p, lot['segment'], lot['factor']):
        # Same archive-break convention as B. Never sell at a missing, unadjusted
        # or post-split quote. A synthetic day-20 write-down is flagged separately.
        lot['broken'] = True
        if age >= 20:
            acc['broken'] += 1
            _sell(acc, lot, day, lot['qty'], opening * lot['mark'] * .70, 'broken', row)
        return
    op, hi, lo, cl = p[5:9]
    locked = hi == lo and hi <= .72 * lot['mark'] * opening + 1e-8
    lot['mark'] = cl / opening
    closes = lot['closes']
    if len(closes) != 59:
        raise ValueError('M MA history')
    below60 = 59 * cl < sum(closes)
    lot['closes'] = closes[1:] + [cl]
    if lot['pending']:
        if not locked:
            _sell(acc, lot, day, lot['qty'], op, lot['pending'], row)
        return
    if not lot['touch']:
        if not locked and 100 * hi >= 130 * opening:
            lot['touch'] = age
            acc['targets'] += 1
            _sell(acc, lot, day, max(1, lot['initial'] // 2),
                  max(op, (130 * opening + 99) // 100), 'target', row)
        else:
            if age == 3:
                lot['weak'] = cl <= opening
            if age >= 20:
                if locked:
                    lot['pending'] = 'time'
                else:
                    _sell(acc, lot, day, lot['qty'], cl, 'time', row)
            elif 10 * cl <= 9 * opening:
                lot['pending'] = 'stop'
            elif age == 5 and lot['weak'] and cl <= opening:
                lot['pending'] = 'early'
            return
    # A target high and a closing MA breach can occur on the same bar.
    if lot['qty'] and below60:
        lot['pending'] = 'sma60'


def _step(acc, day, px, prior, row):
    if prior and prior['timely']:
        _buy(acc, day, px, prior, row)
    for lot in acc['lots']:
        _mark(acc, lot, day, px, row)
    acc['lots'] = [lot for lot in acc['lots'] if lot['qty']]
    nav = acc['cash'] + sum(lot['qty'] * lot['opening'] * lot['mark'] for lot in acc['lots'])
    if (not math.isfinite(nav) or nav <= 0 or acc['cash'] < -.01 or len(acc['lots']) > 10
            or len({lot['code'] for lot in acc['lots']}) != len(acc['lots'])):
        raise ValueError('M account')
    peak = max(acc['peak'], nav)
    acc.update(nav=nav, peak=peak, dd=min(acc['dd'], nav / peak - 1))


def settle(book, day, px):
    prior = book.get('next')
    if (prior and prior['entry'] != day) or (book['history'] and book['history'][-1]['date'] >= day):
        raise ValueError('M calendar')
    if prior:
        book.pop('next')
    valid = bool(prior and prior['timely'])
    row = dict(date=day, buy=[], sell=[], skip=[], timely=valid)
    # B comparison has its own balance. B's regular shadow account is never touched.
    base = book['base']
    audit = dict(buy=[], sell=[], skip=[])
    forward.step(base, day, px, prior, False, audit=audit)
    base['bought'] += len(audit['buy'])
    for sale in audit['sell']:
        _finish(base, sale['net'])
        base['realized'] += sale['pnl']
        base['targets'] += int(sale['why'] == 'target')
    _step(book['account'], day, px, prior, row)
    for acc in (book['account'], base):
        if acc['bought'] != acc['exits'] + len(acc['lots']):
            raise ValueError('M fill reconciliation')
    book['days'] += 1
    book['missed'] += int(not valid)
    row.update(nav=round(book['account']['nav']), base=round(base['nav']))
    book['history'].append(row)
    del book['history'][:-WINDOW]


def receipt(store, book):
    """Only an append-only upload completed before the opening counts as timely."""
    n = book['next']
    assets = [name for name in store.assets if name.startswith(PREFIX + n['date'] + '-')]
    if len(assets) != 1:
        raise ValueError('M receipt')
    name = assets[0]
    meta = store.request('/releases/assets/' + str(store.assets[name]))
    if meta['name'] != name or meta['state'] != 'uploaded':
        raise ValueError('M upload')
    stamp = dt.datetime.fromisoformat(meta['updated_at'])
    if stamp.tzinfo is None:
        raise ValueError('M receipt zone')
    confirmed = stamp.astimezone(b.collect.KST).strftime('%Y%m%d%H%M%S')
    if confirmed < n['date'] + '153000':
        raise ValueError('M receipt before close')
    n['confirmed'] = confirmed
    if confirmed >= n['entry'] + '090000':
        n['timely'] = False


def summary(book):
    """Omit archived MA windows and redundant signals from the dashboard packet."""
    out = {k:book[k] for k in ('version', 'capital', 'start', 'days', 'missed', 'history')}
    for key in ('account', 'base'):
        acc = book[key]
        lots = [{k:l[k] for k in ('code', 'name', 'market', 'date', 'opening', 'qty',
                                   'age', 'touch', 'pending', 'broken', 'mark') if k in l}
                for l in acc['lots']]
        out[key] = dict(acc, lots=lots)
    out['next'] = {k:v for k,v in book['next'].items() if k not in ('primary', 'allow', 'seed')}
    return out


def update(store, key, sig, frames, scan):
    """Persist an independent, frozen M/B decision for the supplied session."""
    day = sig['date']
    stamps = sorted(m[1] for name in store.assets
                    if (m := re.fullmatch(PREFIX + r'(\d{8})-\d+-[a-f0-9]{64}\.es1', name)))
    if len(stamps) != len(set(stamps)) or (stamps and stamps[-1] > day):
        raise ValueError('M journal conflict')
    source = hashlib.sha256(b.encode(sig)).hexdigest()
    book = new()
    if stamps:
        last = stamps[-1]
        book = json.loads(store.read(PREFIX + last, key)['book.json'])
        if (book['version'] != VERSION or book['next']['date'] != last
                or book['capital'] != forward.START or book['next']['entry'] != b.next_open(last)):
            raise ValueError('M journal schema')
        receipt(store, book)
        if last == day:
            if source != book['source']:
                raise ValueError('M source changed')
            return summary(book)
        due = b.posting.sessions_after(last, day)
        if not due or [f[0] for f,_ in frames[-len(due):]] != due:
            raise ValueError('M price gap')
        for frame, _ in frames[-len(due):]:
            settle(book, frame[0], frame[1])
    output = scan()
    frozen = lock(sig, output, frames, b.collect.today())
    book.update(next=frozen, source=source)
    book.setdefault('start', frozen['entry'])
    if len(store.assets) >= 990:
        raise ValueError('M capacity')
    data = {'book.json':b.encode(book)}
    store.write(PREFIX + day, key, data)
    if store.read(PREFIX + day, key) != data:
        raise ValueError('M readback')
    receipt(store, book)
    return summary(book)

