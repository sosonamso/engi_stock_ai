"""Date-local price leadership and path-based pattern definitions."""
from dataclasses import dataclass
import numpy as np

from ..data import C, H, L, VOL, SEG
from ..pullback.events import Events, find


@dataclass
class Trend:
    valid: np.ndarray
    score: np.ndarray
    trend: np.ndarray
    launch: np.ndarray
    pivot: np.ndarray
    trough: np.ndarray
    vol: np.ndarray
    ma50: np.ndarray
    ma150: np.ndarray
    ma200: np.ndarray
    slope: np.ndarray


@dataclass
class Setup:
    e: Events
    masks: dict
    rank: np.ndarray
    pivot: np.ndarray  # reference frozen at formation, no later prices


def percentiles(raw):
    _, ix, n = np.unique(raw, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - n * .5)[ix] / len(raw)


def stack(now, ma50, ma150, ma200, slope, hi, lo, rs):
    return ((now > ma50) & (ma50 > ma150) & (ma150 > ma200) & (slope > 0)
            & (hi >= -.25) & (lo >= .30) & (rs >= .70))


def leadership(db):
    """Score only against stocks with complete information on that day."""
    n = db.n
    valid = np.zeros(n, bool)
    score, pivot, trough, avg, f, m, s, slope = (np.zeros(n) for _ in range(8))
    for start in range(0, n, 6144):
        idx = np.arange(start, min(start+6144, n))
        ii = idx[db.t[idx] >= 251]
        if not len(ii):
            continue
        bars = db.lut[db.t[ii,None]+np.arange(-251,1), db.sid[ii,None]]
        seg = db.tape[bars, SEG]
        keep = (seg[:,-1] > 0) & (seg == seg[:,-1:]).all(1)
        ii = ii[keep]
        bars = bars[keep]
        valid[ii] = True
        c = db.tape[bars, C]
        r = c[:, -1:] / c[:, [-64,-127,-190,0]] - 1.
        score[ii] = .2 * (r[:,0]+r.sum(1))
        f[ii], m[ii], s[ii] = (c[:, -k:].mean(1) for k in (50,150,200))
        slope[ii] = s[ii] / c[:, -220:-20].mean(1) - 1.
        pivot[ii] = db.tape[bars[:, -51:-1], H].max(1)
        trough[ii] = c[:, -61:-1].min(1)
        avg[ii] = db.tape[bars[:, -51:-1], VOL].mean(1)
    for t in range(251, db.days):
        sl = db.sl(t)
        use = valid[sl]
        if use.sum() >= 2:
            score[sl][use] = percentiles(score[sl][use])
        else:
            valid[sl] = False
            score[sl] = 0.
    now = db.tape[db.lut[db.t,db.sid], C]
    trend = valid & stack(now, f, m, s, slope, db.x[:,24], db.x[:,25], score)
    launch = valid & (now > pivot) & (now >= 1.20*trough)
    return Trend(valid, score, trend, launch, pivot, trough, avg, f, m, s, slope)


def inverse(db):
    """Indices on non-eligible days are missing, even if the symbol traded."""
    rev = np.full(db.lut.shape, -1, 'i4')
    rev[db.t, db.sid] = np.arange(db.n)
    return rev


def dedup(sid, t, source=None, cooldown=10):
    """Prefer the most recent source on the same day, never the best outcome."""
    order = np.lexsort((-(t if source is None else source).astype('i8'), sid, t))
    last, keep = {}, []
    for j in order:
        k, day = int(sid[j]), int(t[j])
        if day > last.get(k, -10000)+cooldown:
            keep.append(j)
            last[k] = day
    take = np.asarray(keep, dtype=int)
    return take


def original(db, tr):
    e = find(db)
    ix = e.ix
    dry = db.x[ix,41] <= .8
    tt = tr.trend[ix]
    rs = tr.score[ix]
    return Setup(e, dict(all=np.ones(len(e),bool), rs=rs>=.70, trend=tt,
                         dry=dry, quiet=tt & dry, market=tt & dry & db.allowed[e.t],
                         elite=tt & (rs >= .90), weak=~tt),
                 rs, e.peak)


def retest_flags(p, h, l, c, v, avg):
    """Arrays begin on launch. Each row is one breakout, columns are ages."""
    high = np.maximum.accumulate(h,axis=1)
    # Only post-breakout sessions can cancel a retest.
    intact = np.logical_and.accumulate(np.column_stack([
        np.ones(len(p),bool), (l[:,1:] >= .94*p[:,None]) & (c[:,1:] >= .97*p[:,None])]),axis=1)
    tap = (intact & (l <= 1.02*p[:,None]) & (c >= .99*p[:,None])
           & (c <= 1.05*p[:,None]) & (c <= .97*high))
    tap[:,:2] = False
    quiet = np.zeros_like(tap)
    quiet[:,1:] = (v[:,1:]+v[:,:-1]) <= 1.6*avg[:,None]
    return tap, quiet, high


def retests(db, tr, rev):
    ii = np.flatnonzero(tr.launch)
    start, sym = db.t[ii], db.sid[ii]
    t = start[:,None]+np.arange(16)
    q = db.tape[db.lut[np.minimum(t, db.days-1), sym[:,None]]]
    good = np.logical_and.accumulate(q[:,:,SEG]==q[:,:1,SEG],axis=1)
    good &= t<db.days
    tap, quiet, high = retest_flags(tr.pivot[ii], *[q[:,:,j] for j in (H,L,C,VOL)], tr.vol[ii])
    tap &= good
    # A first touch outside the investible panel ends this attempt.
    r = np.flatnonzero(tap.any(1))
    age = tap[r].argmax(1)
    when = start[r]+age
    target = rev[when,sym[r]]
    use = np.flatnonzero(target >= 0)
    keep = use[dedup(sym[r[use]], when[use],start[r[use]])]
    j, d, ix = r[keep], age[keep], target[keep]
    src = ii[j]
    peak = high[j,d]
    peak_day = start[j]+np.where(np.arange(16)<=d[:,None],q[j,:,H],-1.).argmax(1)
    e = Events(ix, db.t[ix], db.sid[ix], peak, peak_day, tr.trough[src], start[j])
    assert (e.t >= e.origin+2).all() and (e.day <= e.t).all()
    tt, power, dry = tr.trend[src], db.x[src,40] >= 1.5, quiet[j,d]
    primary = tt & power & dry
    return Setup(e, dict(all=np.ones(len(ix),bool), trend=tt, power=tt & power,
                         quiet=primary, dry=dry, normal=tt & power & ~dry,
                         both=primary & tr.trend[ix], strong=primary & (tr.score[src]>=.90),
                         market=primary & db.allowed[e.t], weak=primary & ~db.allowed[e.t]),
                 tr.score[src], tr.pivot[src])


def coil_path(h, l, c):
    """Find a left peak, a trough, a rebound, then a smaller shakeout.
    The decision itself uses only the 65 sessions ending at the given close.
    """
    if h.shape != l.shape or h.shape[1] != 65 or c.shape != (len(h),):
        raise ValueError('65 highs and lows and last close required')
    r, pos = np.arange(len(h)), np.arange(65)[None,:]
    a = 64-np.argmax(h[:,::-1],axis=1)
    i = np.argmin(np.where((pos>a[:,None]) & (pos<61),l,np.inf),axis=1)
    b = np.argmax(np.where((pos>i[:,None]) & (pos<=62),h,-np.inf),axis=1)
    j = np.argmin(np.where(pos>b[:,None],l,np.inf),axis=1)
    p, q, u, v = h[r,a], h[r,b], l[r,i], l[r,j]
    deep, small = 1-u/p, 1-v/q
    valid = ((a<=54) & (i>=a+2) & (b>=i+2) & (j>b) & (u<v)
             & (deep>=.08-1.e-10) & (deep<=.35+1.e-10)
             & (small>=.015-1.e-10) & (small<=.09+1.e-10)
             & (small<=.70*deep+1.e-10) & (q>=.90*p) & (q>=.5*(p+u))
             & (c>=.96*q) & (c<=q))
    return valid, a, i, b, j, deep, small


def coils(db, tr):
    rows = []
    idx = np.flatnonzero(tr.trend)
    for start in range(0,len(idx),4096):
        ix = idx[start:start+4096]
        bars = db.lut[db.t[ix,None]+np.arange(-64,1),db.sid[ix,None]]
        h, l = db.tape[bars,H], db.tape[bars,L]
        valid, a, i, b, j, deep, small = coil_path(h,l,db.tape[bars[:,-1],C])
        r = np.flatnonzero(valid)
        for k in r:
            rows.append((ix[k],h[k,a[k]],a[k],l[k,i[k]],h[k,b[k]],small[k]))
    mat = np.asarray(rows,float).reshape(-1,6)
    ix = mat[:,0].astype('i8')
    k = dedup(db.sid[ix],db.t[ix])
    ix = ix[k]
    t = db.t[ix]
    e = Events(ix, t, db.sid[ix], mat[k,1], t-64+mat[k,2].astype(int), mat[k,3], t)
    bars = db.tape[db.lut[t[:,None]+np.arange(-4,1),db.sid[ix,None]]]
    quiet = bars[:,:,VOL].mean(1)<=.80*tr.vol[ix]
    tight = mat[k,5]<=.05
    return Setup(e,dict(all=np.ones(len(e),bool), quiet=quiet, tight=tight,
                        thin=quiet & tight, market=quiet & db.allowed[t],
                        weak=quiet & ~db.allowed[t], strong=quiet & (tr.score[ix]>=.90),
                        turn=quiet & (bars[:,-1,C]>bars[:,-2,H]), normal=~quiet),
                 tr.score[ix],mat[k,4])


def follow(db, tr, rev, base, mode):
    """Close confirmation five sessions after or sooner. Never backdate a fill."""
    if mode not in ('reclaim','break'):
        raise ValueError('unknown setup')
    e = base.e
    t, k = e.t,e.sid
    live = np.ones(len(e),bool)
    px = base.pivot
    hits = np.full(len(e),-1,int)
    for d in range(1,6):
        day = np.minimum(t+d,db.days-1)
        a = db.tape[db.lut[day,k]]
        past = db.tape[db.lut[day-1,k]]
        live &= (t+d<db.days) & (a[:,SEG]==past[:,SEG])
        if mode=='reclaim':
            live &= (a[:,L]>=.94*px) & (a[:,C]>=.97*px) & (a[:,C]<=1.08*px)
            trigger = a[:,C]>past[:,H]
        else:
            live &= (a[:,C]>=.91*px) & (a[:,L]>=e.base)
            trigger = a[:,C]>px
        fired = live & trigger
        hits[fired] = rev[day[fired], k[fired]]
        live &= ~fired
    use = np.flatnonzero(hits>=0)
    use = use[dedup(k[use],db.t[hits[use]],t[use])]
    ix = hits[use]
    ev = Events(ix,db.t[ix],db.sid[ix],e.peak[use],e.day[use],e.base[use],t[use])
    selected = {name:m[use] for name,m in base.masks.items()}
    selected['launch'] = selected['quiet'] & (db.x[ix,40]>=1.5)
    selected['still'] = selected['quiet'] & tr.trend[ix]
    selected['entryBull'] = selected['quiet'] & db.allowed[ev.t]
    return Setup(ev,selected,base.rank[use],px[use])
