"""Finite fitted style library for the SLME Hold'em experiment.

This is an action-class/hand-feature approximation to the 80 heuristics, not
their exact behavioral strategies or a reproduction of the paper's Leduc game.
Both hidden cards and the latent style are marginalized, with one style per
hand. Opponent cards are never arguments to inference or mixture fitting.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from ..ranges import (BOARD_SIZE, COMBO_CLASS, board_features, dead_mask,
                      action_index, equity_vs, _seed)
from .slme import logsumexp

ASSET = Path(__file__).with_name('style_library.npz')
PROFILE = Path(__file__).with_name('slme_profile.json')


def pre_key(record):
    return int(record[0] == 1), min(record[6], 2)


def post_key(record):
    return record[1] - 1, 0 if record[4] == 0 else 1 if record[6] <= 1 else 2


class StyleLibrary:
    def __init__(self, pre, post, bands, ids):
        self.pre = np.asarray(pre, dtype=float)
        self.post = np.asarray(post, dtype=float)
        self.bands = np.asarray(bands, dtype=int)
        self.ids = tuple(ids)
        n = len(ids)
        if self.pre.shape != (n, 2, 3, 13, 4) or self.post.shape != (n, 3, 3, 20, 3):
            raise ValueError('Unexpected style-library shape')
        if self.bands.shape != (169,) or self.bands.min() < 0 or self.bands.max() > 12:
            raise ValueError('Invalid hand bands')
        for table in (self.pre, self.post):
            if not np.isfinite(table).all() or (table <= 0).any():
                raise ValueError('Style likelihoods must be finite and positive')
            np.testing.assert_allclose(table.sum(axis=-1), 1., atol=2e-7)

    def action_probabilities(self, record, board):
        """Shape (styles, 1326, action classes), conditioned on basic legality."""
        if record[1] == 0:
            position, raises = pre_key(record)
            table = self.pre[:, position, raises][:, self.bands[COMBO_CLASS], :].copy()
        else:
            street, facing = post_key(record)
            features, _ = board_features(tuple(board[:BOARD_SIZE[record[1]]]))
            table = self.post[:, street, facing][:, features, :].copy()
        if record[4] == 0:
            table[:, :, 0] = 0  # Checking is legal; folding is not.
        if record[7] <= record[4]:
            table[:, :, 2:] = 0  # No chips beyond the call.
        table /= table.sum(axis=-1, keepdims=True)
        return table

    def joint(self, history, board, known, opponent):
        live = ~dead_mask(tuple(known))
        if not live.any():
            raise ValueError('No compatible private hands')
        joint = np.full((len(self.ids), 1326), -np.inf)
        joint[:, live] = -np.log(live.sum())
        for record in history:
            if record[0] == opponent:
                likelihood = self.action_probabilities(record, board)[:, :, action_index(record[2], record[1])]
                with np.errstate(divide='ignore'):
                    joint += np.log(likelihood)
        return joint

    def log_likelihood(self, observation):
        if set(observation) != {'history', 'board', 'known', 'opponent'}:
            raise ValueError('Only a partial public observation is accepted')
        return logsumexp(self.joint(**observation), axis=1)

    def posterior(self, observation, weights):
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(self.ids),) or (weights < 0).any() or not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError('Invalid mixture weights')
        joint = self.joint(**observation)
        with np.errstate(divide='ignore'):
            joint += np.log(weights / weights.sum())[:, None]
        normalizer = logsumexp(joint.reshape(-1))
        if not np.isfinite(normalizer):
            raise ValueError('Observation impossible under the library')
        probability = np.exp(joint - normalizer)
        return probability.sum(axis=0), probability.sum(axis=1)


@lru_cache(maxsize=1)
def library():
    with np.load(ASSET, allow_pickle=False) as data:
        return StyleLibrary(data['pre'], data['post'], data['bands'], data['ids'].tolist())


@lru_cache(maxsize=1)
def profile():
    data = json.loads(PROFILE.read_text())
    if data.get('schema_version') != 1 or tuple(data['ids']) != library().ids:
        raise ValueError('SLME profile does not match the library')
    return data


def public_observation(result, hero, opponent):
    """Training-data boundary: read ONLY hero cards and public history/board.

    The simulator's trace contains all cards for offline label generation. Do
    not pass the trace itself to SLME. Even showdown opponent cards are omitted.
    """
    board = tuple(result['board'])
    return {'history': tuple(tuple(r) for r in result['history']), 'board': board,
            'known': tuple(result['holes'][hero]) + board, 'opponent': opponent}


def equity_for(o, weights=None):
    weights = profile()['weights'] if weights is None else weights
    observation = {'history': o.history, 'board': o.board, 'known': tuple(o.hole) + tuple(o.board),
                   'opponent': 1 - o.seat}
    posterior, styles = library().posterior(observation, weights)
    eq = equity_vs(o.hole, o.board, [posterior], 600, _seed(o.hole, o.board, o.history))
    top = sorted(zip(library().ids, styles), key=lambda x: -x[1])[:3]
    return eq, [{'id': sid, 'probability': float(p)} for sid, p in top]
