"""T07: T05 with parameters found by the automatic tuner.

pokerlab/tuning.py started from S55 with range equity switched on and searched
fourteen of its parameters by successive halving. Every candidate was scored
by paired deals against the mixed field at six-max 100 bb, with each deal
played from every seat. The values below are copied from
poker_lab/tuning_results/S55r_mixed_6max_100bb.json, which also holds the
check on 2,000 held-out deals and on two other fields. The tuner aimed at one
field and one format; the library benchmark shows how it does elsewhere.
"""
from dataclasses import replace

from . import Policy, register

TUNED = {'open_fraction': 0.5, 'late_bonus': 0.1815, 'value_equity': 0.6314, 'call_margin': 0.094,
         'bet_pot': 1.2553, 'bluff': 0.0209, 'semi_bluff': 0.1987, 'cbet': 0.3, 'trap': 0.0, 'check_raise': 0.0,
         'protect': 0.0, 'pot_control': 0.9, 'realization': 0.82, 'push_bb': 1.5433}


@register('T07', 'Tuned range-aware S55 · parameters found by the tuner',
          'pokerlab/tuning.py on S55 with ranges; tuning_results/S55r_mixed_6max_100bb.json',
          'Every spot; tuned against the mixed field at six-max 100 bb')
class TunedRangeAware(Policy):
    editable_as = ('S55', {'ranges': True, **TUNED})

    def __init__(self):
        super().__init__()
        from ..agent import Agent
        self.inner = Agent(replace(self.fallback.strategy, id='T07', ranges=True, **TUNED))

    def decide(self, o, draw):
        action = self.inner.decide(o, draw)
        self.details = {'policy_path': 'range_equity' if o.history else 'random_equity',
                        'scope': 'Tuned S55 parameters with equity against the estimated ranges'}
        return action
