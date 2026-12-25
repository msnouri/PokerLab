"""Load the trained networks and evaluate them with numpy."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
KEYS = ('w1', 'wc', 'b1', 'w2', 'b2', 'w3', 'b3', 'w4', 'b4')
MIXED = (0, 1, 3, 5, 8)  # the balanced player folds, calls, bets half the pot, the pot or everything
FLOOR = .05  # and drops what it would do less often than this, which is mostly fitting error
DEEP = 6  # T10 never raises by more than the pot, except all-in for up to this many times the pot
MARGINS = (.3, .1)  # how far below the best action another one still counts as equal, among strangers and for
                    # players with a long record: this share of the pot, after calling, plus the best value


class Network:
    """Three hidden layers. `values` returns what each of the nine actions is worth in units of `features.unit`.

    In cash games folding is worth exactly zero. The tournament network learns its value too. The balanced
    player's network gives the logarithms of its action frequencies instead, which `mix` turns into shares.
    """

    def __init__(self, weights, meta=None, learned_fold=False):
        self.w = {k: np.asarray(weights[k], dtype=np.float32) for k in KEYS}
        self.meta = meta or {}
        self.inputs = self.w['w1'].shape[0]
        self.learned_fold = learned_fold or bool(self.meta.get('payouts'))
        shapes = [self.w[k].shape for k in ('w1', 'w2', 'w3', 'w4')]
        if any(a[1] != b[0] for a, b in zip(shapes, shapes[1:])) or not all(np.isfinite(v).all() for v in self.w.values()):
            raise ValueError('Invalid value-network weights')

    def values(self, x, cls):
        w = self.w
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

    `pot` counts the call and is in the unit of the values. `familiarity` runs from 0 for strangers towards 1.
    """
    strange, known = MARGINS
    return (strange + (known - strange) * familiarity) * (pot + np.maximum(best, 0))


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
