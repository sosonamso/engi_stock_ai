"""Manual, research-only model export. No trading or dashboard integration."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import numpy as np

from ..data import Panel
from ..evaluate import emit
from .events import features,find
from .model import Bundle,checked_bytes
from .walk import walk

FILENAME = 'pullback.npz'
TAG = 'research_pullback_v1_2026'
# Content identity of the evaluated, calendar-2026 ensemble. Never replace this
# snapshot with a model chosen after looking at the comparison-period returns.
IDENTITY = '7b426f6afdb03519f05610d48eb59fb7d16f95d0840044b0a84d3f888dcb9aa1'


def decode(blob):
    if hashlib.sha256(blob).hexdigest()!=IDENTITY:
        raise ValueError('unrecognized weights')
    b = Bundle.unpack(blob)
    if (b.cutoff, b.shape, b.norm.shape, len(b.nets))!=(20251230,(40,8),(2,103),6):
        raise ValueError('wrong model schema')
    return b


def score_day(db,b,day):
    """Use only history through the decision, no future liquidity or fill test."""
    if day not in db.dates or not str(day).startswith('2026') or int(day)<=b.cutoff:
        raise ValueError('outside calendar-2026 prediction window')
    t = db.dates.index(day)
    import copy
    view = copy.copy(db)
    view.days,view.n = t+1,int(db.ptr[t+1])
    all_rows = find(view)
    e = all_rows.subset(all_rows.t==t)
    if not len(e):
        return np.empty(0,int),np.empty((0,4)),np.empty(0,bool),np.empty(0,bool)
    return e.ix,*b.predict(*features(view,e))


def create(db):
    """Fit and verify with no access to archive credentials."""
    fit = walk(db,controls=False)
    use = np.flatnonzero(db.year[fit.e.t]==2026)
    blob,digest = checked_bytes(fit.latest,fit.x[use],fit.seq[use])
    b = decode(blob)
    p,signal,high = b.predict(fit.x[use],fit.seq[use])
    np.testing.assert_allclose(p,fit.prob['joint'][use],atol=1.e-6)
    # Ensure scoring one past date on its prefix reproduces the batch output.
    dates = np.unique(fit.e.t[use])
    for t in [dates[0],dates[len(dates)//2],dates[-1]]:
        ids,q,s,h = score_day(db,b,db.dates[t])
        same = fit.e.t[use]==t
        np.testing.assert_array_equal(ids,fit.e.ix[use][same])
        np.testing.assert_allclose(q,p[same],atol=1.e-6)
        np.testing.assert_array_equal(s,signal[same])
        np.testing.assert_array_equal(h,high[same])
    emit('pbVerified',cutoff=b.cutoff,digest=digest,size=len(blob),dates=len(dates),
         checked=len(use),prefixes=3)
    return blob


def stage(db):
    if any(os.environ.get(name) for name in ('GH_TOKEN','KRX_TOKEN','GITHUB_TOKEN')):
        raise PermissionError('offline model stage only')
    os.umask(0o077)
    with (db.root/FILENAME).open('xb') as f:
        f.write(create(db))


def persist(store,key,blob):
    """Keep at most one authenticated copy in the already private archive."""
    if not key.strip():
        raise ValueError('missing key')
    decode(blob)
    if sum(k.startswith(TAG+'-') for k in store.assets)>1:
        raise ValueError('ambiguous model')
    payload = {FILENAME:blob}
    previous = store.read(TAG,key)
    if previous:
        if previous != payload:
            raise ValueError('immutable model conflict')
        return 'preserved'
    if len(store.assets)>=990:
        raise ValueError('archive capacity')
    store.write(TAG,key,payload)
    restored = store.read(TAG,key)
    if restored!=payload:
        raise ValueError('private readback mismatch')
    decode(restored[FILENAME])
    return 'verified'


def read_private():
    """Explicit authenticated read only. No writes, model downloads to disk or logs."""
    from vault import Draft
    data = Draft().read(TAG,os.environ['KRX_TOKEN'].strip())
    if set(data)!={FILENAME}:
        raise ValueError('model not present')
    return decode(data[FILENAME])


def local():
    parser = argparse.ArgumentParser(description='One-time offline pullback research, no orders')
    parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True,help='new private file, never overwritten')
    action = parser.add_subparsers(dest='action',required=True)
    action.add_parser('fit')
    s = action.add_parser('score')
    s.add_argument('--day',required=True,help='YYYYMMDD')
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument('--weights',type=Path)
    src.add_argument('--private',action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    db = Panel(args.panel)
    if args.action=='fit':
        data = create(db)
    else:
        b = read_private() if args.private else decode(args.weights.read_bytes())
        ids,p,s,h = score_day(db,b,args.day)
        # Only anonymous, panel-local indices. New issues receive no backfill.
        rows = [dict(panel_row=int(i),alias=int(db.sid[i]),target=float(v[0]),
                     adverse=float(v[1]),net_positive=float(v[2]),reclaim=float(v[3]),
                     over55=bool(a),past_decile=bool(c)) for i,v,a,c in zip(ids,p,s,h)]
        data = json.dumps(dict(day=args.day,cutoff=b.cutoff,research_only=True,
                               rows=rows),allow_nan=False,indent=2).encode()
    with args.out.open('xb') as f:
        f.write(data)


if __name__=='__main__':
    local()
