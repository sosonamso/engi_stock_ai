"""Daily EngiStock B report. All computation and encryption happen on the runner."""
import base64
import datetime as dt
import hashlib
import json
import os
from collections import deque
from pathlib import Path
import sys
import traceback

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

import b_tracking as tracking
import collect
import factors
import feature_store as fs
import panel
import posting
import rank_ic
import score10
import swing_data as data
from vault import Draft

ROOT = Path(__file__).resolve().parent
VERSION = 'engistock.b.1'
BUNDLE = 'bcoef1_'
AAD = b'EngiStock/KR/B/1'
# Known answer from the previous fixed Dec 7 replay. Do not log constituents.
REFERENCE = 'a41f3c32df7fb855d32eab75a5c3915a0b0ca15d8b284c84c8366ccda0cf5028'


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def next_open(stamp):
    day = dt.datetime.strptime(stamp, '%Y%m%d').date()
    for _ in range(15):
        day += dt.timedelta(days=1)
        if posting.session(day):
            return day.strftime('%Y%m%d')
    raise ValueError('trading calendar')


def design(values):
    # Match swing_data's float32 on-disk ranks followed by risk_model.fit_utility.
    z = score10.percentiles(values).astype('float32').astype('float64')
    breadth = (values[:, [20, 21]] > 0).mean(axis=0)
    return np.column_stack([z, z*z, z*z*z, z*(2*breadth[0]-1), z*(2*breadth[1]-1)])


def outcomes(q):
    # Only prices inside the signal's continuous segment can resolve a label.
    _, px, keys, _, _ = q[0]
    path = np.full((len(keys), 20, 4), np.nan)
    for i, k in enumerate(keys):
        if not px.get(k):
            raise ValueError('missing eligible quote')
        for t in range(1, 21):
            p = q[t][1].get(k)
            if not p or p[0] != px[k][0]:
                break
            path[i, t-1] = p[1:5]
    path /= path[:, 0:1, 0:1].copy()
    label = data.barrier(path, .15, .07, 20)
    value = np.where(label == 1, .15, np.where(label == 2, -.07,
                    np.clip(path[:, 19, 1]-1, -.07, .15)))
    return label >= 0, value + .5 * np.minimum(value, 0.)


def fit(frames, year):
    """Stream 20-session matured outcomes. Annual boundary is the outcome date."""
    q = deque(maxlen=21)
    grams, rhs = {}, {}
    last = ''
    count = 0
    for frame, _ in frames:
        day = frame[0]
        if day[:4] >= year:
            break
        if day <= last:
            raise ValueError('order')
        last = day
        if day < '20140101':
            continue
        q.append(frame)
        if len(q) < 21:
            continue
        mask, target = outcomes(q)
        if mask.sum() < 100:
            continue
        x = design(q[0][3])[mask]
        x -= x.mean(axis=0)
        y = target[mask]
        yr = day[:4]
        if yr not in grams:
            grams[yr] = np.zeros((250, 250))
            rhs[yr] = np.zeros(250)
        grams[yr] += x.T @ x / len(x)
        rhs[yr] += x.T @ (y - y.mean()) / len(x)
        count += 1
    if not count or next_open(last)[:4] != year:
        raise ValueError('incomplete training history')
    gram = sum(grams.values())
    coef = np.linalg.solve(gram + .03*np.trace(gram)/250*np.eye(250), sum(rhs.values()))
    return dict(year=year, last=last, days=count, weights=coef.tolist())


def rank(frame, names, weights):
    day, px, keys, x, _ = frame
    if (len(keys) < 100 or x.shape != (len(keys), 50) or not np.isfinite(x).all()
            or len(set(keys)) != len(keys) or not (x[:, 32] > 0).all()):
        raise ValueError('invalid features')
    score = design(x) @ weights
    if not np.isfinite(score).all():
        raise ValueError('invalid rank')
    order = np.lexsort((-x[:, 44], -score))
    stocks = []
    for j in order[:10]:
        k = keys[j]
        price = px[k]
        if not price or not names[k].strip() or price[1] <= 0 or price[5] <= 0:
            raise ValueError('incomplete quote')
        close = round(price[2] * price[5] / price[1])
        stocks.append(dict(name=names[k], code=k[1].decode('ascii'), market=factors.MARKETS[k[0]],
                           close=close, change=x[j, 0], week=x[j, 1], month=x[j, 2],
                           stop=max(.04, min(.12, 2*x[j, 32]))))
    above = int(np.sum(x[:, 20] > 0))
    return dict(date=day, entry=next_open(day), above=above, total=len(x),
                allow=2*above >= len(x), stocks=stocks)


def weights_for(store, key, year, origin):
    label = BUNDLE + year
    cached = store.read(label, key)
    if cached:
        obj = json.loads(cached['model.json'])
    else:
        obj = fit(rank_ic.stream(store, key, reader=data.frame), year)
        obj.update(origin=origin, schema=fs.SCHEMA, version=VERSION)
    if (obj['year'] != year or obj['last'][:4] >= year or next_open(obj['last'])[:4] != year
            or obj['days'] < 1000 or obj['origin'] != origin or obj['schema'] != fs.SCHEMA
            or obj['version'] != VERSION):
        raise ValueError('training lineage')
    coef = np.array(obj['weights'])
    if coef.shape != (250,) or not np.isfinite(coef).all():
        raise ValueError('weights')
    if not cached:
        if len(store.assets) >= 990:
            raise ValueError('archive capacity')
        store.write(label, key, {'model.json': encode(obj)})
    print('B_MODEL_OK', year, obj['last'], obj['days'], flush=True)
    return coef


def latest_frames(store, key, count, reader=data.frame):
    groups = panel.baseline()
    names, fp, plan, done, lineage = fs.partitions(store, groups)
    labels = list(plan)
    if not labels or len(done) != len(labels):
        raise ValueError('pending features')
    sources = [s for label in labels for s in plan[label]]
    frames = []
    for idx in reversed(range(len(labels))):
        label = labels[idx]
        arrays, meta = fs.checked(store, key, label, lineage[label], done[labels[idx-1]] if idx else '')
        expected = []
        for source in plan[label]:
            expected += ([d for d in groups[source[len(panel.HIST):]] if d not in collect.CLOSED]
                         if source.startswith(panel.HIST) else [source[len(panel.DAILY):]])
        if list(meta['sessions']) != expected or meta['last'] != expected[-1]:
            raise ValueError('date alignment')
        for src in reversed(plan[label]):
            n = sources.index(src)
            prev = sources[n-1] if n else ''
            _, files, state = next(fs.inputs(store, key, [src], names, fp, prev, groups))
            for day in reversed(state['sessions']):
                arr = factors.load(arrays[day+'.npy'])
                if len(arr) != meta['sessions'][day]['rows']:
                    raise ValueError('eligible count')
                frames.append(reader(day, files[day+'.csv'], arr))
                if len(frames) == count:
                    return frames[::-1], sources, names
    raise ValueError('short history')


def compute(store, key, now):
    # A verified private checkpoint freezes previously selected names and ranks.
    _, _, plan, done, lineage = fs.partitions(store, panel.baseline())
    if not done or len(done) != len(plan):
        raise ValueError('pending features')
    from archive import END
    source = {}
    for part in plan:
        code = part[len(fs.PREFIX):]
        if len(code) == 8 or code == END[:4]:
            date = code if len(code) == 8 else END
            source[date] = hashlib.sha256(encode([done[part], lineage[part]])).hexdigest()
    latest = max(source)
    target = posting.target(now)
    if latest < target:
        print('B_WAITING', latest, target, flush=True)
        return None
    if latest != target:
        raise ValueError('calendar mismatch')
    history, count, generated = tracking.restore(store, key, source, latest)
    if not count:
        return dict(version=tracking.VERSION, generated=generated, days=tracking.public_days(history))
    frames, sources, names = latest_frames(store, key, count)
    coefs = {}
    for frame, table in frames:
        day = frame[0]
        year = day[:4]
        if day > posting.target(now) or (history and history[-1]['entry'] != day):
            raise ValueError('calendar mismatch')
        if year not in coefs:
            prior = [names[s] for s in sources if s.split('_')[1][:4] < year]
            origin = hashlib.sha256(encode(prior)).hexdigest()
            coefs[year] = weights_for(store, key, year, origin)
        row = rank(frame, table, coefs[year])
        if day == '20261207':
            digest = hashlib.sha256(','.join(p['code'] for p in row['stocks']).encode()).hexdigest()
            if digest != REFERENCE or (row['above'], row['total']) != (346, 523):
                raise ValueError('prior replay mismatch')
            print('B_WEEK_REPLAY_OK', flush=True)
        tracking.append(history, row, frame[1], collect.today())
    if history[-1]['date'] != latest:
        raise ValueError('last date mismatch')
    generated = collect.today().isoformat(timespec='seconds')
    report = dict(version=tracking.VERSION, generated=generated, days=tracking.public_days(history))
    if len(encode(report)) > tracking.SIZE:
        raise ValueError('oversize tracking report')
    tracking.save(store, key, source, history, generated)
    print('B_TRACK_OK', latest, 'frames', count, flush=True)
    return report


def seal(payload, public):
    if not isinstance(public, rsa.RSAPublicKey) or public.key_size != 3072:
        raise ValueError('recipient')
    key = AESGCM.generate_key(bit_length=256)
    wrapped = public.encrypt(key, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()),
                                             algorithm=hashes.SHA256(), label=None))
    iv = os.urandom(12)
    # Fixed-size padding avoids leaking basket details through packet length.
    clear = encode(payload)
    size, aad = ((tracking.SIZE, tracking.AAD) if payload.get('version') == tracking.VERSION
                 else (24576, AAD))
    if len(clear) > size:
        raise ValueError('report too large')
    cipher = AESGCM(key).encrypt(iv, clear.ljust(size), aad)
    return base64.b64encode(wrapped + iv + cipher).decode('ascii')


def run():
    secret = os.environ['KRX_TOKEN'].strip()
    if not secret:
        raise ValueError('missing key')
    public = serialization.load_pem_public_key((ROOT/'b_web_public.pem').read_bytes())
    now = collect.today()
    report = compute(Draft(), secret, now)
    if report is None:
        return
    last = report['days'][-1]['date']
    fingerprint = hashlib.sha256(public.public_bytes(serialization.Encoding.DER,
                                 serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()
    envelope = dict(version=tracking.VERSION, date=last, recipient=fingerprint, packet=seal(report, public))
    Path(os.environ['B_OUTPUT']).write_bytes(encode(envelope))
    print('B_READY', last, 'sessions', len(report['days']), flush=True)


if __name__ == '__main__':
    try:
        run()
    except Exception as e:
        print('B_FAILED', type(e).__name__, [f.lineno for f in traceback.extract_tb(e.__traceback__)])
        sys.exit(1)
