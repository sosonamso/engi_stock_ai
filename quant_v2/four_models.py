"""Daily application of the frozen swing_lab models. No brokers, no live labels.

Only the first eligible close in each year needs the full encrypted history.
Cache the fitted weights and scalers as numbers, never executable objects.
"""
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import b_web as b
from swing_lab import network, shortlist, universe
from swing_lab.chart import candles
from swing_lab.data import Panel, save_panel, HOLD
from swing_lab.paired import charts, detail
from swing_lab.research import context
from swing_lab.vintage import DECAY

SEEDS = network.SEEDS
MODELS = ('mlp', 'lstm', 'edge')
CACHE = 'fourfit1_'


def normalize(data, name, x, training=False):
    """Reproduce network.standardize and shortlist.normalize, including dtypes."""
    market = not name.startswith('b_')
    if training:
        axes = tuple(range(x.ndim-1))
        if market:
            center = x.mean(axis=axes, dtype='f8').astype('f4')
            spread = np.maximum(x.std(axis=axes, dtype='f8').astype('f4'), 1.e-6)
        else:
            center, spread = x.mean(axes), x.std(axes)
            spread[spread < 1.e-7] = 1.
        data[name+'_mean'], data[name+'_sd'] = center, spread
    center, spread = data[name+'_mean'], data[name+'_sd']
    if center.shape != (x.shape[-1],) or spread.shape != center.shape or not np.all(spread>0):
        raise ValueError('invalid scaler')
    result = np.clip((x-center)/spread, -5., 5.)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite inputs')
    return result.astype('f4') if market else result


def build(kind, seed):
    if kind == 'edge':
        return shortlist.model('lstm', seed, 55, (60, 8))
    return universe.model_for(kind, seed)


def train(kind, data, x, y, seq):
    for seed in SEEDS:
        net = build(kind, seed)
        net.fit(x, y, seq, epochs=8, batch=384 if kind == 'edge' else 1024, lr=.002)
        for j, a in enumerate(net.params):
            data[f'{kind}_{seed}_{j}'] = a
    print('FOUR_MODEL_FIT', kind, flush=True)


def fit(db, year):
    if db.dates[-1][:4] >= year or b.next_open(db.dates[-1])[:4] != year:
        raise ValueError('annual cutoff')
    data = {}
    rows = network.sample(db, int(year))
    if np.max(db.t[rows])+HOLD >= db.days:
        raise ValueError('market maturity')
    x = normalize(data, 'x', context(db, rows)[0], True)
    seq = normalize(data, 'seq', charts(db, rows, False), True)
    y = db.net[rows].astype('f4')
    train('mlp', data, x, y, None)
    train('lstm', data, x, y, seq)
    del x, seq, y
    db.train_b(first=2016, decay=DECAY)
    table, _ = shortlist.make_tables(db, db.top(db.base))
    labeled = np.flatnonzero(np.isfinite(table.y))
    if np.max(table.t[labeled])+HOLD >= db.days:
        raise ValueError('shortlist maturity')
    bx = normalize(data, 'b_x', table.x[labeled], True)
    bs = normalize(data, 'b_seq', table.seq[labeled], True)
    train('edge', data, bx, table.y[labeled], bs)
    return data


def pack(data, meta):
    buf = io.BytesIO()
    np.savez(buf, **data)
    return {'params.npz':buf.getvalue(), 'lineage.json':b.encode(meta)}


def restore(files, meta):
    if json.loads(files['lineage.json']) != meta:
        raise ValueError('training lineage')
    with np.load(io.BytesIO(files['params.npz']), allow_pickle=False) as z:
        data = {k:z[k] for k in z.files}
    if any(a.dtype not in (np.float32, np.float64) or not np.isfinite(a).all()
           for a in data.values()):
        raise ValueError('unsafe parameters')
    return data


def ensemble(kind, data, x, seq):
    output = []
    for seed in SEEDS:
        net = build(kind, seed)
        for j, a in enumerate(net.params):
            src = data[f'{kind}_{seed}_{j}']
            if a.dtype != src.dtype or a.shape != src.shape:
                raise ValueError('model shape')
            a[:] = src
        output.append(net.predict(x, seq))
    if kind == 'edge':
        return shortlist.blend(output)
    return np.mean(np.asarray(output, dtype='f4')[:,:,0], axis=0)


def feature_rows(frames, weights, sig):
    """Build the identical 53 and 55 inputs and the 12- and 60-step sequences."""
    frames = frames[-61:]
    day, _, keys, x, _ = frames[-1][0]
    if (day != sig['date'] or len(frames) != 61 or len(keys) != sig['total']
            or not np.isfinite(x).all() or not (x[:,32] > 0).all()
            or int((x[:,20]>0).sum()) != sig['above']):
        raise ValueError('feature date')
    raw = b.design(x) @ weights
    ids = np.lexsort((-x[:,44], -raw))[:10]
    chosen = [keys[i] for i in ids]
    if chosen != [b.tracking.identity(v) for v in sig['primary']]:
        raise ValueError('B rank parity')
    breadth = np.asarray([(f[3][:,[20,21]]>0).mean(0) for f, _ in frames])
    z = b.score10.percentiles(x).astype('f4')[ids]
    atr = x[ids,32]
    feat = np.column_stack([z, np.tile(breadth[-1], (10,1)), np.log(atr)])
    b_feat = np.column_stack([feat, raw[ids], np.arange(10)/9.])
    path = np.empty((10,61,7))
    for t,(f,_) in enumerate(frames):
        for i,k in enumerate(chosen):
            p = f[1][k]
            path[i,t] = [int(p[0]), *p[1:6], p[9]*p[5]/p[1]]
    if not np.all(path>0) or not (path[:,:,0]==path[:,:1,0]).all():
        raise ValueError('discontinuous input')
    weekly = candles(path).astype('f4')
    daily = detail(path).astype('f4').reshape(10,60,6)
    b_seq = np.concatenate([daily, np.tile(breadth[1:], (10,1,1))], axis=2)
    return feat.astype('f4'), weekly, b_feat, b_seq, atr


def predict(data, inputs):
    feat, weekly, b_feat, b_seq, _ = inputs
    x = normalize(data, 'x', feat)
    seq = normalize(data, 'seq', weekly)
    mlp = ensemble('mlp', data, x, None)
    lstm = ensemble('lstm', data, x, seq)
    subset = ensemble('edge', data, normalize(data, 'b_x', b_feat),
                      normalize(data, 'b_seq', b_seq))
    ev = network.expected(subset)[0]
    return dict(mlp=mlp.tolist(), lstm=lstm.tolist(), ev=ev.tolist(),
                upside=(subset[:,0]*subset[:,1]).tolist(),
                downside=((1-subset[:,0])*subset[:,2]).tolist())


def check_reference(old, sig, x, out):
    """Independent comparison to the pre-existing manual lab seal, if present."""
    anchor = old['origin']
    digest = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    if (old['version']!='engistock.shadow.1' or old['featureHash'] != digest
            or any(sig[k] != anchor[k] for k in ('date','entry','allow'))
            or anchor['top'] != [s['code'] for s in sig['primary']]
            or old['seeds'] != list(SEEDS)):
        raise ValueError('reference mismatch')
    if sig['allow']:
        for name in ('mlp','lstm','ev'):
            ref = old['ev'] if name=='ev' else old['market'][name]
            if not np.allclose(out[name], ref, rtol=0, atol=1.e-5):
                raise ValueError('reference forecast mismatch')


def forecast(store, key, sig, frames, sources, names):
    day, year = sig['date'], sig['date'][:4]
    prior = [names[s] for s in sources if s.split('_')[1][:4]<year]
    origin = hashlib.sha256(b.encode(prior)).hexdigest()
    weights = b.weights_for(store, key, year, origin)
    inputs = feature_rows(frames, weights, sig)
    last = json.loads(store.read(b.BUNDLE+year,key)['model.json'])['last']
    meta = dict(version=1, year=year, last=last, origin=origin, seeds=list(SEEDS))
    label = CACHE+year
    if sum(n.startswith(label+'-') for n in store.assets)>1:
        raise ValueError('ambiguous annual checkpoint')
    cached = store.read(label, key)
    files = cached
    if not files:
        with tempfile.TemporaryDirectory(prefix='engi-fit-') as tmp:
            stream = b.rank_ic.stream(store,key,reader=partial(b.data.frame,bars=True))
            save_panel(stream, Path(tmp), end=last)
            files = pack(fit(Panel(Path(tmp)), year), meta)
    out = predict(restore(files, meta), inputs)
    rec = store.read('shadowlab1_'+day,key)
    if rec:
        check_reference(json.loads(rec['shadow.json']), sig, frames[-1][0][3], out)
    if not cached:
        if len(store.assets)>=989:
            raise ValueError('capacity')
        store.write(label, key, files)
    out.update(cutoff=last, model=hashlib.sha256(files['params.npz']).hexdigest())
    print('FOUR_MODEL_OK', year, last, 'restored' if cached else 'fitted', flush=True)
    return out, inputs[-1].tolist()
