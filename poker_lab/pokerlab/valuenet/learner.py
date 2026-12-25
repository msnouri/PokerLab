"""The network that both trainers fit, with its optimizer and its store of labelled decisions. numpy only."""
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from . import native

HERE = Path(__file__).parent
SIZES = (256, 128, 96)
KEYS = ('w1', 'wc', 'b1', 'w2', 'b2', 'w3', 'b3', 'w4', 'b4')


def init(sizes, rng):
    d, k, a = native.CASH, native.NCLASS, native.NACT
    h1, h2, h3 = sizes
    he = lambda n, m: (rng.standard_normal((n, m)) * np.sqrt(2 / n)).astype(np.float32)
    zero = lambda *s: np.zeros(s, dtype=np.float32)
    return {'w1': he(d, h1), 'wc': he(k, h1) * .3, 'b1': zero(h1), 'w2': he(h1, h2), 'b2': zero(h2),
            'w3': he(h2, h3), 'b3': zero(h3), 'w4': he(h3, a) * .1, 'b4': zero(a)}


def widen(w):
    """A cash network with the sixteen prize inputs added. They start out ignored."""
    extra = native.DENSE - w['w1'].shape[0]
    return {**{k: v.copy() for k, v in w.items()},
            'w1': np.vstack([w['w1'], np.zeros((extra, w['w1'].shape[1]), dtype=np.float32)])}


def forward(w, x, cls):
    a1 = np.maximum(x @ w['w1'] + w['wc'][cls] + w['b1'], 0)
    a2 = np.maximum(a1 @ w['w2'] + w['b2'], 0)
    a3 = np.maximum(a2 @ w['w3'] + w['b3'], 0)
    return a1, a2, a3, a3 @ w['w4'] + w['b4']


def gradients(w, x, cls, legal, y, mix=False):
    """Loss and gradients over the actions marked in `legal`: squared error, or cross-entropy when `y` is an
    action mix and the network gives its logarithm. In cash games folding is worth exactly zero and is left out.
    """
    n = len(x)
    a1, a2, a3, q = forward(w, x, cls)
    if mix:
        p = np.exp(np.where(legal > 0, q, -1e9) - np.where(legal > 0, q, -1e9).max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        loss = float(-(y * np.log(p + 1e-9)).sum() / n)
        e = (p - y) / n
    else:
        e = (q - y) * legal
        loss = float((e * e).sum() / legal.sum())
        e *= 2 / n
    d3 = (e @ w['w4'].T) * (a3 > 0)
    d2 = (d3 @ w['w3'].T) * (a2 > 0)
    d1 = (d2 @ w['w2'].T) * (a1 > 0)
    onehot = sparse.csr_matrix((np.ones(n, dtype=np.float32), (cls, np.arange(n))), shape=(native.NCLASS, n))
    return loss, {'w4': a3.T @ e, 'b4': e.sum(0), 'w3': a2.T @ d3, 'b3': d3.sum(0), 'w2': a1.T @ d2, 'b2': d2.sum(0),
                  'w1': x.T @ d1, 'wc': onehot @ d1, 'b1': d1.sum(0)}


class Adam:
    def __init__(self, w):
        self.m = {k: np.zeros_like(v) for k, v in w.items()}
        self.v = {k: np.zeros_like(v) for k, v in w.items()}
        self.t = 0

    def step(self, w, g, lr, b1=.9, b2=.999):
        self.t += 1
        scale = lr * np.sqrt(1 - b2 ** self.t) / (1 - b1 ** self.t)
        for k in w:
            m, v = self.m[k], self.v[k]
            m *= b1
            m += (1 - b1) * g[k]
            v *= b2
            v += (1 - b2) * g[k] * g[k]
            w[k] -= scale * m / (np.sqrt(v) + 1e-8)


def save(path, w, meta):
    np.savez_compressed(path, meta=json.dumps(meta), **{k: v.astype(np.float16) for k, v in w.items()})


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].astype(np.float32) for k in KEYS}, json.loads(str(data['meta']))


class Buffer:
    """The most recent labelled decisions."""

    def __init__(self, size, width=native.CASH):
        self.size, self.count, self.at = size, 0, 0
        self.x = np.zeros((size, width), dtype=np.float16)
        self.cls = np.zeros(size, dtype=np.uint8)
        self.legal = np.zeros((size, native.NACT), dtype=np.uint8)
        self.y = np.zeros((size, native.NACT), dtype=np.float32)

    def add(self, x, cls, mask, y, rng, fold=False, room=None):
        """Store rows in random order, so a slice of the buffer is a random batch.

        Without `room` the oldest rows go first. With it the buffer may hold that many rows, and new ones
        that do not fit replace random old ones, so all earlier rounds are thinned out alike.
        """
        order = rng.permutation(len(x))
        legal = ((mask[order, None] >> np.arange(native.NACT)) & 1).astype(np.uint8)
        if not fold:
            legal[:, 0] = 0
        n = len(x)
        if room is None:
            to = (self.at + np.arange(n)) % self.size
            self.at = (self.at + n) % self.size
            self.count = min(self.size, self.count + n)
        else:
            fresh = min(n, max(0, min(self.size, int(room)) - self.count))
            to = np.concatenate([np.arange(self.count, self.count + fresh),
                                 rng.choice(self.count, n - fresh, replace=False) if n > fresh else np.arange(0)])
            self.count += fresh
        self.x[to], self.cls[to], self.legal[to], self.y[to] = x[order], cls[order], legal, y[order]

    def batch(self, rng, n):
        k = int(rng.integers(0, self.count - n + 1))
        to = slice(k, k + n)
        return self.x[to].astype(np.float32), self.cls[to], self.legal[to].astype(np.float32), self.y[to]


class Learner:
    """The weights, their running average (the version that plays), the optimizer and the labelled decisions."""

    def __init__(self, w, size, rng, rate=.002, fold=False, mix=False):
        self.w, self.average, self.opt = w, {k: v.copy() for k, v in w.items()}, Adam(w)
        self.buffer, self.rng, self.rate = Buffer(size, w['w1'].shape[0]), rng, rate
        self.fold, self.mix, self.before = fold, mix, None

    def store(self, x, cls, mask, y, room=None):
        """Add labelled decisions (see `Buffer.add` for `room`)."""
        self.buffer.add(x, cls, mask, y, self.rng, self.fold, room)

    def close(self):
        """Begin the closing rounds: drop the labels that used the critic and remember the weights so far."""
        self.buffer.count = self.buffer.at = 0
        self.before = {k: v.copy() for k, v in self.average.items()}

    def result(self):
        """The weights that play. After closing rounds that is halfway between before and now: it takes up most of
        what they corrected and little of the luck in them."""
        return {k: (v + self.before[k]) / 2 for k, v in self.average.items()} if self.before else self.average

    def collect(self, threads, workers, generate, count):
        """Run `generate(k, n)` on every worker, store what it returns and hand it back."""
        jobs = [threads.submit(generate, k, count // workers) for k in range(workers)]
        parts = [job.result()[:4] for job in jobs]
        for part in parts:
            self.store(*part)
        return parts

    def fit(self, steps, batch, lr):
        losses = []
        for _ in range(steps):
            loss, g = gradients(self.w, *self.buffer.batch(self.rng, batch), self.mix)
            norm = float(np.sqrt(sum(float((v * v).sum()) for v in g.values())))
            if norm > 5:
                g = {k: v * (5 / norm) for k, v in g.items()}
            self.opt.step(self.w, g, lr)
            for k in self.w:
                self.average[k] += self.rate * (self.w[k] - self.average[k])
            losses.append(loss)
        return float(np.mean(losses))


def cut(done, most=.8):
    """How often a labelled hand stops at the learner's next decision and takes the network's value of it.

    Hands are played to the end at first, while the network knows nothing.
    """
    return min(most, .1 * done)


def cosine(lr, done, total):
    """Learning rate after `done` of `total` rounds, falling to 4 % of where it started."""
    return float(lr * (.04 + .96 * .5 * (1 + np.cos(np.pi * done / max(1, total - 1)))))
