"""Past-only KRX daily panel. Never impute a trade, delisting payoff or dividend."""
from collections import Counter
import csv
import io
import math
import re

import collect

COLUMNS = ('date market ticker name open high low close volume value_krw market_cap shares '
           'quality security reference event segment factor adj_open adj_high adj_low adj_close '
           'adj_volume valid_days mean_amount20 eligible').split()
ISSUES = 'noticed_on market ticker last_seen reason'.split()
SPAC = re.compile(r'스팩|기업인수목적|기업인수[0-9]+호|SPAC[0-9]*$', re.I)
REIT = re.compile(r'(?<!메)리츠(?:[0-9]+호?)?$|부동산투자회사|위탁관리부동산|REIT[S]?$', re.I)
FUND = re.compile(r'선박투자회사|인프라투융자|뮤추얼펀드|증권투자회사|맥쿼리인프라|맵스리얼티|투융자회사|선박[0-9]+호|^동북아[0-9]+호|^아시아퍼시픽[0-9]+호')
PREF = re.compile(r'(?:[0-9]*우[BC]?|우선주|\(우\))$', re.I)
COMMON = ('COMMON','COMMON_EST')
# Share count ratios alone cannot identify corporate actions.
MULTIPLES = (2, 3, 4, 5, 10, 20, 25, 50, 100)


def classify(code, name, sector='', master=None):
    """Prefer dated security metadata. The fallback universe is always provisional."""
    n = name.replace(' ', '')
    if SPAC.search(n) or '기업인수목적' in sector:
        return 'SPAC'
    if REIT.search(n) or '부동산투자' in sector:
        return 'REIT'
    if FUND.search(n):
        return 'FUND'
    if master:
        kind, group = master
        if '우선' in kind:
            return 'PREFERRED'
        if kind == '보통주' and group == '주권':
            return 'COMMON'
        return 'OTHER'
    if not code.endswith('0'):
        return 'PREFERRED_EST' if PREF.search(n) else 'OTHER_EST'
    return 'COMMON_EST' if n else 'UNKNOWN'


def reference_price(raw, close):
    """Check the signed price difference against the displayed percentage."""
    try:
        diff = collect.number(raw.get('CMPPREVDD_PRC'))
        rate = float(str(raw.get('FLUC_RT')).replace(',', ''))
        ref = close - diff
        if ref > 0 and math.isfinite(rate) and abs(100 * diff / ref - rate) <= 0.011:
            return ref
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def link(prev_close, prev_shares, shares, ref, close):
    if not prev_close or prev_close <= 0 or not ref:
        return 'NO_BASIS', None
    if abs(close / ref - 1) > 0.305:
        return 'LARGE_MOVE', None
    if prev_close == ref:
        return 'NORMAL', 1.0
    if min(prev_shares or 0, shares or 0) > 0:
        q = shares / prev_shares
        m = max(q, 1 / q)
        # A matching whole multiple AND reciprocal reference change, with tick rounding.
        if (any(abs(m / x - 1) <= 0.0001 for x in MULTIPLES)
                and abs(ref * q / prev_close - 1) <= 0.001):
            return ('SPLIT_LIKE' if q > 1 else 'MERGE_LIKE'), q
    return 'BASIS_CHANGE', None


def table(header):
    buf = io.StringIO(newline='')
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(header)
    return buf, writer


def make_state():
    return dict(day='', active={}, seen={}, counts={}, recent={}, schema=1)


def advance(state, day, batches, master=None):
    """Process exactly one complete two-market session, then advance the checkpoint."""
    if state['schema'] != 1 or day <= state['day'] or set(batches) != set(collect.MARKETS):
        raise ValueError('session order or coverage')
    prior = state['active']
    out, writer = table(COLUMNS)
    missing, event_writer = table(ISSUES)
    active, counts = {}, Counter(days=1)
    for market in collect.MARKETS:
        raw = batches[market]
        parsed = collect.parse(day, market, raw)
        if not parsed:
            raise ValueError('empty session')
        counts[market] = len(parsed)
        for obs, r in zip(parsed, raw):
            _, _, code, name, o, h, l, c, v, value, cap, sh, flag = obs
            key = market + '/' + code
            sec = classify(code, name, str(r.get('SECT_TP_NM','')), (master or {}).get(key))
            prev = prior.get(key)
            ref = reference_price(r, c) if c else None
            quality = flag or 'OK'
            event, scale = 'START', None
            if prev is None:
                if key in state['seen']:
                    event = 'RETURN'
            elif prev['quality'] != 'OK':
                event = 'RESUME'
            elif not flag:
                event, scale = link(prev['close'], prev['shares'], sh, ref, c)
                if (prev['security'] in COMMON) != (sec in COMMON):
                    event, scale = 'TYPE_CHANGE', None
            if flag:
                event, scale = 'BREAK', None
            # A split following no-trade days may be identified but never bridges the gap.
            if prev and not flag and event == 'RESUME' and prev.get('last_trade'):
                old_close, old_sh = prev['last_trade']
                inferred, _ = link(old_close, old_sh, sh, ref, c)
                if inferred in ('SPLIT_LIKE', 'MERGE_LIKE'):
                    event = 'GAP_' + inferred
            if scale is None:
                segment, factor, streak, amounts = day, 1.0, 0, []
            else:
                segment, factor = prev['segment'], prev['factor'] * scale
                streak, amounts = prev['streak'], prev['amounts'][-19:]
            if flag:
                adj = (None,) * 5
            else:
                streak += 1
                amounts.append(c * v)
                adj = (o*factor, h*factor, l*factor, c*factor, v/factor)
            mean = sum(amounts)/20 if len(amounts)==20 else None
            eligible = int(sec in COMMON and streak >= 252 and mean is not None and mean >= 2_000_000_000)
            writer.writerow((*obs[:-1],quality,sec,ref,event,segment,factor,*adj,streak,mean,eligible))
            active[key] = dict(close=c, shares=sh, quality=quality, security=sec,
                               segment=segment, factor=factor, streak=streak, amounts=amounts,
                               last_trade=[c,sh] if not flag else (prev or {}).get('last_trade'))
            counts['rows'] += 1
            counts[quality] += 1
            counts[sec] += 1
            counts[event] += 1
            counts['eligible'] += eligible
            if not flag and sec in COMMON:
                counts['candidate'] += 1
                if streak < 252:
                    counts['short_history'] += 1
                elif not eligible:
                    counts['thin'] += 1
    codes = {k.split('/')[1] for k in active}
    for k in sorted(prior.keys() - active.keys()):
        m, t = k.split('/')
        reason = 'MARKET_MOVE_REVIEW' if t in codes else 'ABSENT_REVIEW'
        event_writer.writerow((day, m, t, state['day'], reason))
        counts[reason] += 1
    if (counts['rows'] != counts['OK']+counts['CHECK']+counts['NO_VOLUME']
            or counts['candidate'] != counts['short_history']+counts['thin']+counts['eligible']):
        raise ValueError('panel totals')
    total = Counter(state['counts'])
    total.update(counts)
    state['seen'].update(dict.fromkeys(active, day))
    state.update(day=day, active=active, recent=dict(counts), counts=dict(total))
    return out.getvalue().encode(), missing.getvalue().encode(), counts
