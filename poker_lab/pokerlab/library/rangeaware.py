"""T05: S55 with equity measured against estimated opponent ranges.

The decision rules and parameters are S55's. The only change is the equity
the rules read: against the ranges pokerlab/ranges.py estimates from the
betting so far, instead of against random hands with a heuristic penalty for
betting pressure.
"""
from dataclasses import replace

from . import Policy, register


@register('T05', 'Range-aware S55 · equity against estimated ranges',
          'S55 rules; ranges fitted to simulated play (pokerlab/ranges.py)',
          'Every spot; range equity once anyone has acted, random-hand equity before that')
class RangeAwareS55(Policy):
    editable_as = ('S55', {'ranges': True})

    def __init__(self):
        super().__init__()
        from ..agent import Agent
        self.inner = Agent(replace(self.fallback.strategy, id='T05', ranges=True))

    def decide(self, o, draw):
        action = self.inner.decide(o, draw)
        self.details = {'policy_path': 'range_equity' if o.history else 'random_equity',
                        'scope': 'S55 rules with equity against the estimated ranges'}
        return action
