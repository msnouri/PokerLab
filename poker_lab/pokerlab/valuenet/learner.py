"""The network that the trainers fit, with its optimizer and its stores of labelled decisions.

numpy does the fitting, or fit.c on processors with a matrix unit.
"""
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from scipy import sparse

from . import native

HERE = Path(__file__).parent
SIZES = (256, 128, 96)
KEYS = ('w1', 'wc', 'b1', 'w2', 'b2', 'w3', 'b3', 'w4', 'b4')
BLOCK = 256  # batches are put together from this many neighbouring rows of a store, which hold them in random order


def init(sizes, rng, inputs=native.CASH):
    d, k, a = inputs, native.NCLASS, native.NACT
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

    def add(self, x, cls, mask, y, rng, fold=False):
        """Take in rows in random order. The oldest make room for them."""
        order, to = rng.permutation(len(x)), (self.at + np.arange(len(x))) % self.size
        self.x[to], self.cls[to], self.legal[to], self.y[to] = x[order], cls[order], allowed(mask[order], fold), y[order]
        self.at = (self.at + len(x)) % self.size
        self.count = min(self.size, self.count + len(x))

    def starts(self, rng, steps, batch):
        """Where the blocks of every batch begin: one random stretch of the store for each step."""
        return rng.integers(0, self.count - batch + 1, (steps, 1)) + np.arange(0, batch, BLOCK)


class History:
    """All labelled decisions of a self-play run, round after round, with how often the player took each action.

    They lie in temporary files, 534 bytes each, so a long run needs some 27 GB of disk space (set TMPDIR to choose
    where). The system keeps in memory what fits.
    """

    def __init__(self, rounds, states, width):
        self.states, self.done = states, 0

        def room(kind, *shape):
            with TemporaryFile() as file:  # it has no name and goes away with the array
                return np.memmap(file, kind, 'w+', shape=(rounds * states, *shape))
        self.x, self.cls, self.legal = room(np.float16, width), room(np.uint8), room(np.uint8, native.NACT)
        self.y, self.often = room(np.float32, native.NACT), room(np.float32, native.NACT)

    def add(self, x, cls, mask, y, often, rng):
        order, to = rng.permutation(self.states), slice(self.done * self.states, (self.done + 1) * self.states)
        self.x[to], self.cls[to], self.legal[to] = x[order], cls[order], allowed(mask[order], True)
        self.y[to], self.often[to] = y[order], often[order]
        self.done += 1

    def starts(self, rng, steps, batch, power):
        """Where the blocks of every batch begin, each in a round of its own. Round t is drawn in proportion to t to
        this power."""
        shape = steps, -(-batch // BLOCK)
        rounds = (self.done * rng.random(shape) ** (1 / (power + 1))).astype(np.int64)
        return rounds * self.states + rng.integers(0, self.states - BLOCK + 1, shape)


def allowed(mask, fold):
    """One column per action, 1 where its bit is set. Folding counts only with `fold`."""
    out = (mask[:, None] >> np.arange(native.NACT) & 1).astype(np.uint8)
    out[:, 0] *= fold
    return out


def views(flat, like):
    """The parts of a flat vector as a dictionary of weights."""
    out, at = {}, 0
    for k in KEYS:
        out[k] = flat[at:at + like[k].size].reshape(like[k].shape)
        at += like[k].size
    return out


class Learner:
    """The weights, their running average (the version that plays), the optimizer and the labelled decisions.

    `store` is the size of a buffer of its own, or the `History` of a run. `labels` names what to fit there and `power`
    says how much more the later rounds count.
    """

    def __init__(self, w, store, rng, rate=.002, fold=False, mix=False, labels='y', power=0):
        self.flat = np.concatenate([w[k].ravel() for k in KEYS]).astype(np.float32)
        self.flat_average, self.moments, self.steps = self.flat.copy(), np.zeros((2, len(self.flat)), dtype=np.float32), 0
        self.w, self.average = views(self.flat, w), views(self.flat_average, w)
        self.opt = Adam(self.w)
        own = isinstance(store, int)
        self.buffer, self.rng, self.rate = Buffer(store, w['w1'].shape[0]) if own else store, rng, rate
        self.labels, self.starts = getattr(self.buffer, labels), self.buffer.starts if own else partial(store.starts, power=power)
        self.fold, self.mix, self.before = fold, mix, None

    def store(self, x, cls, mask, y):
        """Add labelled decisions."""
        self.buffer.add(x, cls, mask, y, self.rng, self.fold)

    def batch(self, n):
        """Random labelled decisions: inputs, starting hands, legal actions and labels."""
        b = self.buffer
        rows = (self.starts(self.rng, 1, n)[0][:, None] + np.arange(BLOCK)).ravel()[:n]
        return b.x[rows].astype(np.float32), b.cls[rows], b.legal[rows].astype(np.float32), self.labels[rows]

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
        """Mean loss of that many steps."""
        if native.fitter():
            return self.fit_fast(steps, batch, lr)
        return float(np.mean([self.step(batch, lr) for _ in range(steps)]))

    def step(self, batch, lr):
        loss, g = gradients(self.w, *self.batch(batch), self.mix)
        norm = float(np.sqrt(sum(float((v * v).sum()) for v in g.values())))
        if norm > 5:
            g = {k: v * (5 / norm) for k, v in g.items()}
        self.opt.step(self.w, g, lr)
        for k in self.w:
            self.average[k] += self.rate * (self.w[k] - self.average[k])
        return loss

    def fit_fast(self, steps, batch, lr):
        """The same in C, on processors with a matrix unit."""
        b, at = self.buffer, self.starts(self.rng, steps, batch)
        loss = native.fit(self.flat, self.moments, self.flat_average, [self.w[k].shape[1] for k in ('w1', 'w2', 'w3')], b,
                          self.labels, at, batch, lr, self.steps, 5., self.rate, self.mix)
        self.steps += steps
        if self.mix:
            return loss / (steps * batch)
        rows = (at[:, :, None] + np.arange(BLOCK)).reshape(steps, -1)[:, :batch]
        return loss / b.legal[rows].sum()


def cut(done, most=.8):
    """How often a labelled hand stops at the learner's next decision and takes the network's value of it.

    Hands are played to the end at first, while the network knows nothing.
    """
    return min(most, .1 * done)


def cosine(lr, done, total):
    """Learning rate after `done` of `total` rounds, falling to 4 % of where it started."""
    return float(lr * (.04 + .96 * .5 * (1 + np.cos(np.pi * done / max(1, total - 1)))))
