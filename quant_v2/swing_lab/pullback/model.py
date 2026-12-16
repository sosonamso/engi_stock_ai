"""Four binary heads with deep temporal branches; NumPy only, no pickle.

All learned input transformations and thresholds are fitted on the past.
The interface accepts tabular and chronological tensors, never symbols,
future bars, prices used for execution, or a fill flag at inference.
"""
from dataclasses import dataclass
import hashlib
import io
import numpy as np

from ..network import Network, sigmoid, softplus
from ..recurrent import Recurrent

DEEP = ('cnn','lstm','gru')
CONTROLS = ('linear','mlp')
Q = (.50, .75, .90, .95, .99)
WEIGHTS = np.array([1., .40, .25, .30], dtype='f4')


def logit(q):
    p = np.clip(np.asarray(q, dtype='f8'), 1.e-5, 1-1.e-5)
    return np.log(p/(1-p))


def loss(out, target):
    w = WEIGHTS.astype(out.dtype)
    return ((softplus(out)-target*out)@w).mean(), (sigmoid(out)-target)*w/len(out)


def moments(x):
    mu = x.mean(axis=0, dtype=np.float64)
    sd = x.std(axis=0, dtype=np.float64)
    return np.stack([mu, np.where(sd > 1.e-6, sd, 1.)]).astype('f4')


def scale(x, norm):
    data = np.clip((x-norm[0])/norm[1], -5, 5).astype('f4')
    if not np.isfinite(data).all():
        raise ValueError('non-finite model inputs')
    return data


def create(kind, dims, seed, shape):
    if kind in ('gru','lstm'):
        return Recurrent(dims,(40,16),seed,shape,kind,12,np.float32)
    if kind not in ('cnn','linear','mlp'):
        raise ValueError('model')
    return Network(dims, () if kind == 'linear' else (48,16), seed,
                   shape if kind == 'cnn' else None, np.float32)


def learn(kind, x, seq, y, seed, epochs=6, batch=512):
    if not len(x) or y.shape != (len(x),4):
        raise ValueError('training shape')
    shape = None if seq is None else seq.shape[1:]
    model = create(kind,x.shape[1],seed,shape)
    model.params[-1][:] = logit(y.mean(axis=0))
    if not (np.isfinite(x).all() and np.isfinite(y).all() and
            (seq is None or np.isfinite(seq).all())):
        raise ValueError('non-finite training set')
    lr = .003 if kind=='linear' else .002
    for epoch in range(epochs):
        order = model.rng.permutation(len(x))
        for start in range(0, len(order), batch):
            take = order[start:start+batch]
            out, cache = model.forward(x[take], seq[take] if model.seq_shape else None, training=True)
            _, grad = loss(out, y[take])
            model.update(model.backward(cache,grad), lr*(1. if epoch < epochs*.65 else .30))
    return model


def scores(model, x, seq):
    if not len(x):
        return np.empty((0, 4))
    rows = []
    for i in range(0, len(x), 1024):
        s = slice(i, i+1024)
        out, _ = model.forward(x[s], seq[s] if model.seq_shape else None)
        rows.append(sigmoid(out).astype('f8'))
    p = np.vstack(rows)
    if not np.isfinite(p).all():
        raise ValueError('non-finite predictions')
    return p


def platt(raw, events):
    """Monotonic logistic calibration, regularized slope; no new experiments
    are selected according to this calibration step. One row per prior fill.
    """
    if len(raw) < 50:
        return np.array([0.,1.])
    x = logit(raw)
    y = np.asarray(events, dtype='f8')
    center = x.mean()
    a = np.column_stack([np.ones(len(x)), x-center])
    coef = np.array([float(logit(y.mean())),1.])
    for _ in range(30):
        p = sigmoid(a@coef)
        g = a.T@(p-y)+[0., 3.*(coef[1]-1.)]
        h = a.T@((p*(1-p))[:,None]*a)+np.diag([1.e-5,3.])
        step = np.linalg.solve(h,g)
        coef -= np.clip(step,-1.,1.)
        if abs(step).max() < 1.e-8:
            break
    if coef[1] < 0:
        return np.array([float(logit(y.mean())),0.])
    return np.array([coef[0]-center*coef[1],coef[1]])


def calibrate(p, coefs):
    return sigmoid(coefs[0]+coefs[1]*logit(p))


def post(raw, y):
    assert raw.shape == y.shape and raw.shape[1] == 4
    return np.column_stack([platt(a,b) for a,b in zip(raw.T, y.T)])


@dataclass
class Bundle:
    """Offline, trained probability estimator. No market data in a checkpoint."""
    cutoff: int                # last date used, YYYYMMDD
    norm: np.ndarray
    shape: tuple
    nets: list
    coef: np.ndarray
    thresholds: np.ndarray     # raw thresholds from prior predictions only

    def predict(self,x,seq):
        if (x.ndim != 2 or seq.shape != (len(x),*self.shape) or
                x.shape[1] != self.norm.shape[1] or not np.isfinite(seq).all()):
            raise ValueError('input schema')
        x = scale(x,self.norm)
        raw = np.mean([scores(m,x,seq) for m in self.nets], axis=0)
        p = calibrate(raw,self.coef)
        return p, (p[:,0] >= .55), (raw[:,0] >= self.thresholds[2])

    def pack(self):
        info = [1,self.cutoff,self.norm.shape[1],*self.shape,len(self.nets)]
        content = dict(info=np.array(info,dtype='<i8'),norm=self.norm,coef=self.coef,
                       thresholds=self.thresholds)
        for j,m in enumerate(self.nets):
            for f,p in enumerate(m.params):
                content[f'p{j}_{f}'] = p
        buff = io.BytesIO()
        np.savez_compressed(buff,**content)
        return buff.getvalue()

    @classmethod
    def unpack(cls, data):
        if len(data) > 8000000:
            raise ValueError('size')
        with np.load(io.BytesIO(data),allow_pickle=False) as a:
            version, cutoff, dims, steps, channels, count = map(int,a['info'])
            if (version != 1 or not 20100000 < cutoff < 21000000 or
                    not 1 <= dims <= 500 or not 5 <= steps <= 100 or
                    not 1 <= channels <= 40 or count not in (3,6,9)):
                raise ValueError('model schema')
            nets, shape = [], (steps,channels)
            names = {'info','norm','coef','thresholds'}
            def tensor(name,d):
                v = a[name]
                if v.shape != d or v.dtype.kind != 'f' or not np.isfinite(v).all():
                    raise ValueError('tensor schema')
                return v
            norm = tensor('norm',(2,dims))
            if (norm[1]<=0).any():
                raise ValueError('input scale')
            for j in range(count):
                net = create(DEEP[j%3],dims,0,shape)
                for f,p in enumerate(net.params):
                    name = f'p{j}_{f}'
                    names.add(name)
                    p[:] = tensor(name,p.shape)
                nets.append(net)
            if names != set(a.files):
                raise ValueError('extra fields')
            return cls(cutoff,norm,shape,nets,tensor('coef',(2,4)),tensor('thresholds',(5,)))


def checked_bytes(bundle,x,seq):
    blob = bundle.pack()
    other = Bundle.unpack(blob)
    for a,b in zip(bundle.predict(x,seq),other.predict(x,seq)):
        np.testing.assert_array_equal(a,b)
    return blob,hashlib.sha256(blob).hexdigest()
