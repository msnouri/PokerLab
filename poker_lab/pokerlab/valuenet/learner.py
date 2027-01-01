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
from .net import MIXED, part_of

HERE = Path(__file__).parent
SIZES = (256, 128, 96)
KEYS = ('w1', 'wc', 'b1', 'w2', 'b2', 'w3', 'b3', 'w4', 'b4')
BLOCK = 256  # batches are put together from this many neighbouring rows of a store, which hold them in random order
PARTS = 8  # networks of a player who learns by self-play, see `net.part_of`


def init(sizes, rng, inputs=native.CASH, parts=0):
    """Random weights to start from, of one network or of so many in a row."""
    if parts:
        each = [init(sizes, rng, inputs) for _ in range(parts)]
        return {k: np.stack([w[k] for w in each]) for k in KEYS}
    d, k, a = inputs, native.NCLASS, native.NACT
    h1, h2, h3 = sizes
    he = lambda n, m: (rng.standard_normal((n, m)) * np.sqrt(2 / n)).astype(np.float32)
    zero = lambda *s: np.zeros(s, dtype=np.float32)
    return {'w1': he(d, h1), 'wc': he(k, h1) * .3, 'b1': zero(h1), 'w2': he(h1, h2), 'b2': zero(h2),
            'w3': he(h2, h3), 'b3': zero(h3), 'w4': he(h3, a) * .1, 'b4': zero(a)}


def widen(w):
    """A cash network with the sixteen prize inputs added. They start out ignored."""
    *first, inputs, units = w['w1'].shape
    return {**{k: v.copy() for k, v in w.items()},
            'w1': np.concatenate([w['w1'], np.zeros((*first, native.DENSE - inputs, units), dtype=np.float32)], axis=-2)}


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


class Spots:
    """All labelled decisions of a self-play run that one network is for, in the order of the rounds, with how often the
    player took each action.

    They come as spots with `take` hands each that share the public inputs. Blocks of 256 hands lie in the file `path`,
    or a temporary one, some 150 bytes a hand, so a long run needs much disk space (set TMPDIR to choose where). The
    system keeps in memory what fits.
    """

    def __init__(self, most, take, width, path=None):
        self.take, self.count, self.ends, self.width, self.rest = take, 0, [0], width, None
        seen = [c for c in range(native.OWN) if c not in native.READ] + list(range(native.CASH, width))
        self.public = np.array(seen, dtype=np.int32)
        half, spots, some = np.float16, BLOCK // take, len(MIXED)
        kind = np.dtype([('public', half, (spots, len(seen))), ('mask', np.uint16, spots), ('own', half, (BLOCK, 44)),
                         ('y', half, (BLOCK, some)), ('often', half, (BLOCK, some)), ('worth', half, BLOCK),
                         ('cls', np.uint8, BLOCK)])
        size = -(-most // BLOCK)
        if path:
            self.data = np.memmap(path, kind, 'r+' if path.exists() else 'w+', shape=size)
        else:
            with TemporaryFile() as file:  # it has no name and goes away with the array
                self.data = np.memmap(file, kind, 'w+', shape=size)

    def state(self):
        """What `restore` needs besides the file to go on after a stop."""
        return {'ends': np.array(self.ends), **{f'rest{k}': v for k, v in enumerate(self.rest or [])}}

    def restore(self, state):
        self.ends = [int(v) for v in state['ends']]
        self.count, self.rest = self.ends[-1], [state[f'rest{k}'] for k in range(5)] if 'rest0' in state else None

    def add(self, x, cls, mask, y, often, rng):
        """Take in a round: rows of hands, `take` in a row from the same spot. What does not fill a block waits for the
        next round."""
        rows = (rng.permutation(len(x) // self.take)[:, None] * self.take + np.arange(self.take)).ravel()
        new = [v[rows] for v in (x, cls, mask, y, often)]
        x, cls, mask, y, often = (np.concatenate(pair) for pair in zip(self.rest, new)) if self.rest else new
        full = len(x) // BLOCK
        end, to = full * BLOCK, self.data[self.count:self.count + full]
        self.rest = [v[end:] for v in (x, cls, mask, y, often)]
        for name, what in (('public', x[:end:self.take][:, self.public]), ('mask', mask[:end:self.take]),
                           ('own', x[:end, native.OWN:native.OWN + 44]), ('y', y[:end, MIXED]),
                           ('often', often[:end, MIXED]), ('worth', y[:end, native.VALUE]), ('cls', cls[:end])):
            to[name] = what.reshape(to[name].shape)
        self.count += full
        self.ends.append(self.count)

    def starts(self, rng, steps, batch, power=0, lead=0., near=.02, recent=0):
        """The blocks of every batch. Those of round t are drawn in proportion to t to this power, and a share `lead` of
        them from the latest rounds only. With `recent`, all come from that many latest rounds."""
        shape = steps, -(-batch // BLOCK)
        if recent:
            return rng.integers(min(self.ends[max(0, len(self.ends) - 1 - recent)], self.count - 1), self.count, shape)
        at = (self.count * rng.random(shape) ** (1 / (power + 1))).astype(np.int64)
        if lead:
            at = np.where(rng.random(shape) < lead, rng.integers(int((1 - near) * self.count), self.count, shape), at)
        return at

    def rows(self, at, what):
        """These blocks as rows: inputs, starting hands, legal actions and labels."""
        some = self.data[at]
        n, x = len(at) * BLOCK, np.zeros((len(at) * BLOCK, self.width), dtype=np.float32)
        x[:, self.public] = some['public'].reshape(-1, len(self.public)).repeat(self.take, axis=0)
        x[:, native.OWN:native.OWN + 44] = some['own'].reshape(n, 44)
        mask, legal = some['mask'].ravel().repeat(self.take), np.zeros((n, native.NACT), dtype=np.float32)
        y = np.zeros_like(legal)
        if what == 'worth':
            legal[:, native.VALUE], y[:, native.VALUE] = mask >> native.VALUE & 1, some['worth'].ravel()
        else:
            legal[:, MIXED] = mask[:, None] >> np.array(MIXED) & 1
            y[:, MIXED] = some[what].reshape(n, -1)
        return x, some['cls'].ravel(), legal, y * legal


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

    `store` is the size of a buffer of its own, or the `Spots` of a run. `labels` names what to fit there and `draw` says
    which rounds it comes from.
    """

    def __init__(self, w, store, rng, rate=.002, fold=False, labels='y', **draw):
        self.flat = np.concatenate([w[k].ravel() for k in KEYS]).astype(np.float32)
        self.flat_average, self.moments, self.steps = self.flat.copy(), np.zeros((2, len(self.flat)), dtype=np.float32), 0
        self.w, self.average = views(self.flat, w), views(self.flat_average, w)
        self.opt = Adam(self.w)
        self.opt.m, self.opt.v = (views(row, w) for row in self.moments)
        own = isinstance(store, int)
        self.buffer, self.rng, self.rate = Buffer(store, w['w1'].shape[0]) if own else store, rng, rate
        self.labels, self.starts = labels, self.buffer.starts if own else partial(store.starts, **draw)
        self.fold, self.mix, self.before = fold, labels == 'often', None

    def state(self):
        """Everything that fitting has changed, so that it can go on after a stop."""
        return {'flat': self.flat, 'average': self.flat_average, 'moments': self.moments, 'steps': np.array(self.steps)}

    def restore(self, state):
        self.flat[:], self.flat_average[:], self.moments[:] = state['flat'], state['average'], state['moments']
        self.steps = int(state['steps'])

    def store(self, x, cls, mask, y):
        """Add labelled decisions."""
        self.buffer.add(x, cls, mask, y, self.rng, self.fold)

    def batch(self, n):
        """Random labelled decisions: inputs, starting hands, legal actions and labels."""
        b, at = self.buffer, self.starts(self.rng, 1, n)[0]
        if isinstance(b, Spots):
            return b.rows(at, self.labels)
        rows = (at[:, None] + np.arange(BLOCK)).ravel()[:n]
        return b.x[rows].astype(np.float32), b.cls[rows], b.legal[rows].astype(np.float32), b.y[rows]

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

    def use(self, rows, batch, lr):
        """Fit until about so many labelled decisions have been used. Returns the mean loss."""
        return self.fit(max(1, round(rows / batch)), batch, lr)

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
        self.opt.t = self.steps
        self.opt.step(self.w, g, lr)
        self.steps += 1
        for k in self.w:
            self.average[k] += self.rate * (self.w[k] - self.average[k])
        return loss

    def fit_fast(self, steps, batch, lr):
        """The same in C, on processors with a matrix unit."""
        b, at, sizes = self.buffer, self.starts(self.rng, steps, batch), [self.w[k].shape[1] for k in ('w1', 'w2', 'w3')]
        weights = self.flat, self.moments, self.flat_average, sizes
        if isinstance(b, Spots):
            what = ('y', 'often', 'worth').index(self.labels)
            loss = native.fit_spots(*weights, b.width, b, what, at, batch, lr, self.steps, 5., self.rate)
        else:
            loss = native.fit(*weights, b, b.y, at, batch, lr, self.steps, 5., self.rate, self.mix)
        self.steps += steps
        if isinstance(b, Spots):
            return loss / (steps * batch)
        rows = (at[:, :, None] + np.arange(BLOCK)).reshape(steps, -1)[:, :batch]
        return loss / b.legal[rows].sum()


class Team:
    """A learner for each of a player's networks. `stores` holds the labelled decisions of each, or their number."""

    def __init__(self, w, stores, rng, rate=.002, **how):
        self.parts = [Learner({k: v[s] for k, v in w.items()}, store, rng, rate, **how) for s, store in enumerate(stores)]

    def store(self, x, cls, mask, y):
        """Add labelled decisions. Each goes to the network that is for it."""
        of = part_of(x, len(self.parts))
        for k, part in enumerate(self.parts):
            part.store(*(v[of == k] for v in (x, cls, mask, y)))

    def fit(self, steps, batch, lr):
        """Mean loss of each after that many steps."""
        enough = [part.buffer.count >= (1 if isinstance(part.buffer, Spots) else batch) for part in self.parts]
        return [part.fit(steps, batch, lr) if ready else 0. for part, ready in zip(self.parts, enough)]

    def use(self, rows, batch, lr):
        """Fit until about so many labelled decisions have been used. Returns the mean loss."""
        return float(np.mean(self.fit(max(1, round(rows / batch / len(self.parts))), batch, lr)))

    def close(self):
        for part in self.parts:
            part.close()

    @property
    def average(self):
        return {k: np.stack([part.average[k] for part in self.parts]) for k in KEYS}

    def result(self):
        each = [part.result() for part in self.parts]
        return {k: np.stack([w[k] for w in each]) for k in KEYS}

    collect = Learner.collect


def learner_of(w, size, rng, rate=.002, **how):
    """For one network, or for several in a row, with room for `size` labelled decisions."""
    count = len(w['w1']) if w['w1'].ndim == 3 else 0
    return Team(w, [size // count] * count, rng, rate, **how) if count else Learner(w, size, rng, rate, **how)


def cut(done, most=.8):
    """How often a labelled hand stops at the learner's next decision and takes the network's value of it.

    Hands are played to the end at first, while the network knows nothing.
    """
    return min(most, .1 * done)


def cosine(lr, done, total):
    """Learning rate after `done` of `total` rounds, falling to 4 % of where it started."""
    return float(lr * (.04 + .96 * .5 * (1 + np.cos(np.pi * done / max(1, total - 1)))))
