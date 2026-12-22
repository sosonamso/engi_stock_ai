"""Point-in-time M candidate scan. Pure function over verified KRX frames.

Pass b_web.latest_frames(..., HISTORY, reader=partial(swing_data.frame,
bars=True))[0]. No orders, network, filesystem access or training records.
"""
import re

import numpy as np


MODEL = "M-2026.1"
HISTORY = 267  # 252 + at most 15 earlier signals for a 5-20 session handle
LIMIT = 10
BENCHMARK = (0, b"069500")
# Frozen before 2026; the legacy 90-calendar-day buffer and two logistic
# heads use checkpoints at 1, 3, 5, 10, 15 and 20 closing sessions.
# Order: mom120, mom20, width60, rv20, rv5/rv20, ATR14%, log1p(relativeVol5).
LO = np.array([-9.019427071362234, -5.857685609639846, 10.711374335245226,
               1.173086456384331, .23980471071839848, 2.1215, .17295356677913287])
HI = np.array([67.87026270271794, 39.50281748863953, 48.84758677953871,
               7.176549279001807, 1.896400579690446, 9.166400000000003, 2.032422649112628])
CENTER = np.array([17.10095924759188, 7.885477791389891, 24.742356595460613,
                   2.841352985034041, .9564310632213057, 4.549133895705522, .6730967030108066])
SCALE = np.array([14.5641930901298, 8.643382308840556, 7.471546725232357,
                  1.0771112910403002, .39102889717425027, 1.4482501814284447, .33732371389436827])
BETA = np.array([
    [-2.7036346859580944, .041743520592916444, -.13971444176919617, .2653145896544255,
     .10750942414323396, .04415508474860244, .12100624595588523, .000902741086395371],
    [-1.1146501232046981, .05373607689318324, .12623051023133813, .2556901522427479,
     .049125362007873326, .08512549694811355, .08509119723501582, .048385644900450255]
])
UP_CUT = .08269874980265028
DOWN_CUT = .3230681615152979


def scores(x):
    """Both cutoffs are training percentiles, never today's cross-section."""
    x = np.asarray(x, dtype=float)
    if x.shape != (7,) or not np.isfinite(x).all():
        raise ValueError('M feature vector')
    z = (np.clip(x, LO, HI) - CENTER) / SCALE
    p = 1 / (1 + np.exp(-np.clip(BETA[:, 0] + BETA[:, 1:] @ z, -35, 35)))
    p /= max(1., p.sum())
    return float(p[0]), float(p[1])


def features(close, high, low, volume):
    """Replicate lgbm_collect_kr's 150-day window ending *three* sessions ago."""
    c, h, l, v = (np.asarray(a[-153:-3], dtype=float)
                  for a in (close, high, low, volume))
    if c.size != 150 or c[-1] < 1000 or np.ptp(c) == 0 or v.min() <= 0:
        return None
    # Last 120 of the 150 recorded returns, with the same source rounding.
    ret = np.round(100 * (c[-120:] / c[-121:-1] - 1), 4)
    if np.max(np.abs(ret)) > 31:
        return None
    ratios = np.array([round(float(v[i] / v[i-20:i].mean()), 4) for i in range(30, 150)])
    if ratios.min() <= 0:
        return None
    path = np.cumprod(1 + ret / 100)
    rv = np.std(ret[-20:], ddof=1)
    tr = np.maximum.reduce((h[-14:]-l[-14:], np.abs(h[-14:]-c[-15:-1]),
                            np.abs(l[-14:]-c[-15:-1])))
    return np.array([100 * ((1 + ret / 100).prod() - 1),
                     100 * ((1 + ret[-20:] / 100).prod() - 1),
                     100 * (1 - path[-60:].min() / path[-60:].max()),
                     rv, np.std(ret[-5:], ddof=1) / max(rv, .000001),
                     round(float(tr.mean() / c[-1]), 4) * 100,
                     np.log1p(ratios[-5:].mean())])


def trend(c):
    if len(c) < 250:
        return False
    window = c[-252:]
    return (c[-1] > c[-50:].mean() > c[-150:].mean() > c[-200:].mean()
            > c[-220:-20].mean() and c[-1] >= window.min() * 1.25
            and c[-1] >= window.max() * .70)


def cup(c):
    """Return absolute indices of the longest matching cup in a 200-day scan."""
    if not trend(c):
        return None
    start = len(c) - 200
    best = None
    for left in range(start, start + 100):
        high = c[left]
        if high != c[max(start, left-5):left+6].max():
            continue
        bottom = left + np.argmin(c[left:])
        low = c[bottom]
        if bottom - left < 35 or not .15 <= (high-low)/high <= .50:
            continue
        if len(c) - bottom < 10:
            continue
        right = bottom + np.argmax(c[bottom:])
        pivot = c[right]
        if not .90 * high <= pivot <= 1.15 * high or not 5 <= len(c) - right <= 20:
            continue
        handle = c[right:].min()
        if (not .05 <= (pivot-handle)/pivot <= .15 or (handle-low)/(high-low) < .60
                or not .97 * pivot <= c[-1] <= 1.05 * pivot):
            continue
        cand = (right-left, left, right)
        if best is None or cand > best:
            best = cand
    return best[1:] if best else None


def first_cup(c):
    pair = cup(c)
    if not pair:
        return None
    # The prior dates must choose this exact cup themselves. Suppress repeats
    # even when the first sighting scored below the threshold.
    for end in range(pair[1] + 5, len(c)):
        if cup(c[:end]) == pair:
            return None
    return pair


def history(frames, key, minimum):
    """Only continuous traded OHLCV on one quoted price basis."""
    rows = []
    for frame, _ in reversed(frames):
        bar = frame[1].get(key)
        if not bar:
            break
        if len(bar) < 10:
            raise ValueError('M requires bars=True')
        if rows and bar[0] != rows[-1][0]:
            break
        rows.append(bar)
    if len(rows) < minimum:
        return None
    # bar = segment, adjO, adjC, adjH, adjL, O, H, L, C, V, B-reason
    a = np.asarray([b[1:10] for b in reversed(rows)], dtype=float)
    if not np.isfinite(a).all() or (a <= 0).any():
        return None
    scale = a[:, 1] / a[:, 7]
    # Refuse to stitch different raw units, including splits in one segment.
    changes = np.flatnonzero(np.abs(scale / scale[-1] - 1) > 1.e-6)
    if len(changes):
        a = a[changes[-1]+1:]
        if len(a) < minimum:
            return None
    o, h, l, c, v = a[:, 4:].T
    if (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any():
        return None
    return c, h, l, v


def benchmark(frames):
    rows = history(frames[-60:], BENCHMARK, 60)
    if rows is None:
        return 'missing'
    c = rows[0]
    return 'weak' if c[-1] < .85*c[-20] or c[-1] < .90*c[-60] else 'ok'


def scan(frames):
    """Rank first occurrences only. The two heads are scores, not trade odds."""
    if len(frames) < HISTORY:
        raise ValueError('M short history')
    frames = frames[-HISTORY:]
    dates = [f[0] for f, _ in frames]
    if (not all(re.fullmatch(r'20[0-9]{6}', d) for d in dates)
            or dates[-1] < '20260101' or any(x >= y for x, y in zip(dates, dates[1:]))):
        raise ValueError('M session order')
    (day, prices, keys, _, _), names = frames[-1]
    if len(keys) != len(set(keys)) or set(keys) != set(names):
        raise ValueError('M coverage')
    state = benchmark(frames)
    scanned = patterns = 0
    items = []
    for k in keys:
        if k == BENCHMARK:
            continue
        rows = history(frames, k, 252)
        if rows is None:
            continue
        scanned += 1
        c, h, l, v = rows
        if c[-1] < 1000:
            continue
        pair = first_cup(c)
        if not pair:
            continue
        patterns += 1
        if state == 'weak':
            continue
        x = features(c, h, l, v)
        if x is None:
            continue
        up, down = scores(x)
        if up < UP_CUT:
            continue
        left, right = pair
        cur = prices[k]
        items.append(dict(
            code=k[1].decode('ascii'), market=('KOSPI', 'KOSDAQ')[k[0]], name=names[k],
            close=int(c[-1]), segment=cur[0], adjClose=float(cur[2]),
            up=up, down=down, risk=down >= DOWN_CUT, pivot=int(c[right]),
            cupDays=int(right-left), handleDays=int(len(c)-right),
            cupCloses=[int(price) for price in c[left:]],
            volume=round(float(v[-5:].mean()/v[-40:-5].mean()), 2)))
    items.sort(key=lambda x: (-x['up'], x['code']))
    return dict(date=day, model=MODEL, benchmark=state, scanned=scanned,
                patterns=patterns, qualified=len(items), items=items[:LIMIT],
                upCut=UP_CUT, downCut=DOWN_CUT)

