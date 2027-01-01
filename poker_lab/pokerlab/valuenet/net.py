"""Load the trained networks and evaluate them with numpy."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
KEYS = ('w1', 'wc', 'b1', 'w2', 'b2', 'w3', 'b3', 'w4', 'b4')
MIXED = (0, 1, 3, 5, 7, 8)  # the balanced player folds, calls, bets half the pot, the pot, 2.5 pots or everything
FLOOR = .05  # and drops what it would do less often than this, which is mostly fitting error
DEEP = 6  # T10 and T12 go all-in for at most this many times the pot
MARGINS = (1e9, .07)  # how far below the best action another one still counts as equal, at most and for players with a
                      # long record: this share of the pot, after calling, plus the best value


def part_of(x, count):
    """Which of a player's `count` networks is for the spot with these inputs, or for each of several rows. With four there
    is one for every street. With eight the first four are for tables of two players and the others for larger ones."""
    street = np.argmax(x[..., :4], -1)
    return street if count < 8 else street + 4 * (x[..., 4] == 0)


class Network:
    """Three hidden layers. `values` returns what each of the nine actions is worth in units of `features.unit`.

    In cash games folding is worth exactly zero. The tournament network learns its value too. The balanced
    player's network gives the logarithms of its action frequencies instead, which `mix` turns into shares.
    """

    def __init__(self, weights, meta=None, learned_fold=False):
        self.w = {k: np.asarray(weights[k], dtype=np.float32) for k in KEYS}
        self.meta = meta or {}
        self.inputs = self.w['w1'].shape[-2]
        self.learned_fold = learned_fold or bool(self.meta.get('payouts'))
        shapes = [self.w[k].shape[-2:] for k in ('w1', 'w2', 'w3', 'w4')]
        if any(a[1] != b[0] for a, b in zip(shapes, shapes[1:])) or not all(np.isfinite(v).all() for v in self.w.values()):
            raise ValueError('Invalid value-network weights')

    def values(self, x, cls):
        if self.w['w1'].ndim == 2:
            return self._values(self.w, x, cls)
        part = part_of(x, len(self.w['w1']))
        if x.ndim == 1:
            return self._values({k: v[part] for k, v in self.w.items()}, x, cls)
        out = np.zeros((len(x), 9), dtype=np.float32)
        for k in np.unique(part):
            rows = part == k
            out[rows] = self._values({key: v[k] for key, v in self.w.items()}, x[rows], np.broadcast_to(cls, len(x))[rows])
        return out

    def _values(self, w, x, cls):
        a = x @ w['w1'] + w['wc'][cls] + w['b1']
        a = np.maximum(a, 0) @ w['w2'] + w['b2']
        a = np.maximum(a, 0) @ w['w3'] + w['b3']
        q = np.maximum(a, 0) @ w['w4'] + w['b4']
        if not self.learned_fold:
            q[..., 0] = 0
        return q

    def mix(self, x, cls, legal):
        """Action frequencies of the balanced player for rows `x` with hand classes `cls` and these legal actions."""
        use = np.intersect1d(MIXED, list(legal))
        q = self.values(x, cls)[:, use]
        out = np.zeros((len(x), 9))
        out[:, use] = np.exp(q - q.max(1, keepdims=True))
        groups = np.stack([out[:, 0], out[:, 1], out[:, 2:].sum(1)], 1)
        groups[groups < FLOOR * groups.sum(1, keepdims=True)] = 0
        sizes = np.where(out[:, 2:] < FLOOR * groups[:, 2:], 0, out[:, 2:])
        sizes *= groups[:, 2:] / np.maximum(sizes.sum(1, keepdims=True), 1e-12)
        out = np.concatenate([groups[:, :2], sizes], 1)
        return out / out.sum(1, keepdims=True)


def room(best, pot, familiarity):
    """How far below the best action's value another one may be and still count as equal.

    `pot` counts the call and is in the unit of the values. `familiarity` runs from 0 for strangers towards 1. The
    less the opponents are known the wider the margin gets, so that nothing counts as worse among strangers.
    """
    most, known = MARGINS
    return np.minimum(most, known / max(familiarity, 1e-12)) * (pot + np.maximum(best, 0))


def near_best(values, mix, pot, familiarity=0.):
    """Rows of `mix` without the actions worth clearly less than the best one in the same row of `values`.

    The best action alone where hardly anything of the mix is left.
    """
    best = values.argmax(1)
    top = values[np.arange(len(values)), best][:, None]
    kept = np.where(values >= top - room(top, pot, familiarity), mix, 0)
    left = kept.sum(1, keepdims=True)
    return np.where(left > .05, kept / np.maximum(left, 1e-12), np.eye(values.shape[1])[best])


@lru_cache(maxsize=8)
def network(name='weights.npz'):
    with np.load(Path(HERE, name), allow_pickle=False) as data:
        return Network({k: data[k] for k in KEYS}, json.loads(str(data['meta'])), name.startswith('balanced'))
