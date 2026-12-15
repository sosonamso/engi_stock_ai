"""A small NumPy multi-task learner with a linear control and 1-D CNN option.

The four heads estimate P(profit), conditional gain, conditional loss and
P(net return <= -8%). Sizes are trained in units of 10 percentage points.
All trainable layers have analytic gradient tests. No external model download.
"""
import numpy as np

SEEDS = (184, 319, 721)
EPS = 1e-7


def sigmoid(a):
    return 1/(1+np.exp(-np.clip(a, -40, 40)))


def softplus(a):
    return np.maximum(a, 0) + np.log1p(np.exp(-np.abs(a)))


def decode(output):
    pred = sigmoid(output)
    pred[:, 1:3] = softplus(output[:, 1:3])*.1
    return pred


def expected(pred):
    p, win, loss, tail = pred.T
    risk = (1-p)*loss
    return p*win-risk, p*win-1.5*risk


def loss_grad(output, realized):
    """Cross-entropy for binary events, squared error on observed size only."""
    win = (realized > 0).astype(output.dtype)
    tail = (realized <= -.08).astype(output.dtype)
    mask = np.column_stack([win, 1-win])
    dy = sigmoid(output)
    size_residual = (softplus(output[:, 1:3])-10*np.abs(realized[:, None]))*mask
    cost = (softplus(output[:, 0])-win*output[:, 0]
            + .25*(softplus(output[:, 3])-tail*output[:, 3])
            + .8*np.sum(size_residual**2, 1))
    dy[:, 0] -= win
    dy[:, 3] = (dy[:, 3]-tail)*.25
    dy[:, 1:3] *= 1.6*size_residual
    return cost.mean(), dy/len(cost)


def moments(y):
    w = (y > 0)
    return np.array([w.mean(), y[w].mean(), -y[~w].mean(), (y <= -.08).mean()])


def bias_for(y):
    p, g, l, q = moments(y)
    def logit(x):
        x = np.clip(x, .001, .999)
        return np.log(x/(1-x))
    return np.array([logit(p), np.log(np.expm1(10*g)), np.log(np.expm1(10*l)), logit(q)])


def windows(x, stride):
    # N x time x channel -> rows of flattened local 3-bar patches.
    n, steps, channels = x.shape
    a = np.lib.stride_tricks.sliding_window_view(x, 3, axis=1)[:, ::stride]
    return a.transpose(0, 1, 3, 2).reshape(-1, channels*3)


def back_windows(dx, shape, stride):
    out = np.zeros(shape, dtype=dx.dtype)
    blocks = dx.reshape(shape[0], -1, 3, shape[-1])
    for j in range(3):
        out[:, j:j+stride*blocks.shape[1]:stride] += blocks[:, :, j]
    return out


class Network:
    """Temporal branch if sequence is supplied: shared weights across time.
    Two valid stride-1 convolutions, then concatenate all timesteps with tabular.
    """
    def __init__(self, dims, hidden, seed, seq_shape=None, dtype=np.float32):
        self.rng = np.random.default_rng(seed)
        self.params = []
        self.seq_shape = seq_shape

        def layer(n, m, scale):
            self.params.extend([(self.rng.normal(size=(n, m))*scale/np.sqrt(n)).astype(dtype),
                                np.zeros(m, dtype=dtype)])
        if seq_shape:
            t, channels = seq_shape
            assert t >= 5
            layer(3*channels, 12, 1.2)
            layer(3*12, 8, 1.2)
            dims += (t-4)*8
        for h in hidden:
            layer(dims, h, 1.25)
            dims = h
        layer(dims, 4, .08 if hidden else .0)
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.step = 0

    def forward(self, x, seq=None, training=False):
        cache = []
        a = x
        n = len(x)
        for j in range(0, len(self.params), 2):
            conv = self.seq_shape is not None and j < 4
            if conv:
                source = seq if j == 0 else a
                a = windows(source, 1)
            h = a@self.params[j]+self.params[j+1]
            if j == len(self.params)-2:
                cache.append((a, None, None))
                return h, cache
            # Leaky ReLU. Inverted dropout on the dense hidden units.
            derivative = np.where(h >= 0, 1., .1).astype(h.dtype)
            if training and not conv:
                derivative *= (self.rng.random(h.shape) >= .12)/.88
            cache.append((a, derivative, source.shape if conv else None))
            a = h*derivative
            if conv:
                a = a.reshape(n, -1, h.shape[1])
                if j == 2:
                    a = np.column_stack([x, a.reshape(n, -1)])
        raise AssertionError

    def backward(self, cache, dy):
        grads = [None]*len(self.params)
        for j in range(len(self.params)-2, -1, -2):
            a, derivative, shape = cache[j//2]
            if derivative is not None:
                if shape:
                    dy = dy[:, -derivative.size//shape[0]:].reshape(derivative.shape) if j == 2 else dy.reshape(derivative.shape)
                dy = dy*derivative
            grads[j] = a.T@dy
            grads[j+1] = dy.sum(0)
            if j:
                dy = dy@self.params[j].T
                if shape:
                    dy = back_windows(dy, shape, 1)
        return grads

    def update(self, grads, lr):
        self.step += 1
        rate = lr*np.sqrt(1-.999**self.step)/(1-.9**self.step)
        for i, (g, p, m, v) in enumerate(zip(grads, self.params, self.m, self.v)):
            if i % 2 == 0:
                g = g+.0001*p
            m *= .9
            m += .1*g
            v *= .999
            v += .001*g*g
            p -= rate*m/(np.sqrt(v)+EPS)

    def fit(self, x, y, seq=None, epochs=8, batch=1024, lr=.002):
        assert np.isfinite(x).all() and np.isfinite(y).all()
        self.params[-1][:] = bias_for(y)
        probe = self.rng.choice(len(x), min(16384, len(x)), replace=False)
        def measure():
            out, _ = self.forward(x[probe], None if seq is None else seq[probe])
            return loss_grad(out, y[probe])[0]
        losses = [measure()]
        for epoch in range(epochs):
            order = self.rng.permutation(len(x))
            for i in range(0, len(x), batch):
                idx = order[i:i+batch]
                out, cache = self.forward(x[idx], None if seq is None else seq[idx], training=True)
                _, dy = loss_grad(out, y[idx])
                self.update(self.backward(cache, dy), lr*(1 if epoch < epochs*.65 else .35))
            if epoch == 0 or epoch+1 == epochs:
                losses.append(measure())
        assert np.isfinite(losses).all()
        return losses

    def predict(self, x, seq=None):
        pred = []
        for i in range(0, len(x), 4096):
            sl = slice(i, i+4096)
            out, _ = self.forward(x[sl], None if seq is None else seq[sl])
            pred.append(decode(out))
        y = np.vstack(pred)
        assert np.isfinite(y).all()
        return y


def sample(db, year, start=2014, count=96, shift=0):
    """Uniform per date, subsample names. Maturity is the last possible exit day."""
    rng = np.random.default_rng(42000+year+shift)
    ii = []
    for t in np.flatnonzero((db.year >= start) & (db.year < year)):
        if t+20 >= db.days or db.year[t+20] >= year:
            continue
        v = np.flatnonzero(np.isfinite(db.net[db.sl(t)]))+db.ptr[t]
        if len(v) >= count:
            ii.append(rng.choice(v, count, replace=False))
    ids = np.concatenate(ii)
    assert np.max(db.year[db.t[ids]+20]) < year
    return ids


def standardize(train, test):
    dims = tuple(range(train.ndim-1))
    center = train.mean(axis=dims, dtype='f8').astype('f4')
    sd = np.maximum(train.std(axis=dims, dtype='f8').astype('f4'), 1.e-6)
    return (np.clip((train-center)/sd, -5., 5.).astype('f4'),
            np.clip((test-center)/sd, -5., 5.).astype('f4'))
