"""Frozen population produced offline by a PPO-trained local Predictive-DO actor."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import Policy, register

ASSET = Path(__file__).resolve().parents[1]/'research'/'pdo_mixture.json'


@lru_cache(maxsize=1)
def mixture():
    data = json.loads(ASSET.read_text())
    from ..strategies import all_strategies
    if data.get('schema_version') != 1 or data['ids'] != [s.id for s in all_strategies()]:
        raise ValueError('Population asset does not match the heuristic library')
    weights = np.asarray(data['weights'], float)
    if weights.shape != (80,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Invalid population mixture')
    np.testing.assert_allclose(weights.sum(), 1., atol=1e-10)
    return data


@register('T09', 'Predictive DO · HU population mixture (experimental)',
          'Murthy et al. 2026, arXiv:2612.05665; independent local GNN/PPO training and empirical population',
          'Heads-up cash; one heuristic per hand; needs a hand identifier or an engine start-hand signal')
class PredictivePopulation(Policy):
    def __init__(self):
        super().__init__()
        self.data = mixture()
        self.member = None
        self.hand_id = None
        self.ready = False

    def reset_hand(self):
        self.member = None
        self.ready = True

    def decide(self, o, draw):
        if o.players != 2 or o.active != 2 or o.tournament:
            return self.defer(o, draw, 'outside_heads_up_cash')
        if o.hand_id and o.hand_id != self.hand_id:
            self.reset_hand()
            self.hand_id = o.hand_id
        if not self.ready:
            return self.defer(o, draw, 'unknown_hand_boundary')
        if self.member is None:
            from ..agent import Agent
            from ..strategies import all_strategies
            u = min(max(draw, 0.), 1.-1e-15)
            total = 0.
            for strategy, weight in zip(all_strategies(), self.data['weights']):
                if u < total+weight:
                    self.member = Agent(strategy)
                    # Conditional rescaling gives an independent uniform action
                    # draw after choosing the member from the same uniform draw.
                    draw = (u-total)/weight
                    break
                total += weight
            if self.member is None:
                raise RuntimeError('Could not sample the population mixture')
        result = self.member.decide(o, draw)
        self.details = {'policy_path': 'predictive_do_population', 'member': self.member.strategy.id,
                        'scope': 'Frozen empirical-population mixture; one heuristic held fixed throughout this hand'}
        return result
