"""Paper-backed SLME optimizer with a fitted full-Hold'em likelihood adapter."""
from . import Policy, register


@register('T08', 'SLME · HU style-mixture ranges (experimental)',
          'Nguyen et al. 2026, arXiv:2611.40619; fitted Holdem adapter, not paper reproduction',
          'Heads-up cash; frozen population mixture and within-hand style/card inference; S55 elsewhere')
class SLMERanges(Policy):
    def __init__(self):
        super().__init__()
        from ..agent import Agent
        from ..research.style_ranges import library, profile
        library()
        self.weights = profile()['weights']
        self.inner = Agent(self.fallback.strategy)

    def decide(self, o, draw):
        if o.players != 2 or o.active != 2 or o.tournament:
            return self.defer(o, draw, 'outside_heads_up_cash')
        if not o.history or not any(r[0] != o.seat for r in o.history):
            return self.defer(o, draw, 'no_opponent_action')
        from ..research.style_ranges import equity_for
        eq, styles = equity_for(o, self.weights)
        result = self.inner.decide(o, draw, equity_override=eq)
        self.details = {'policy_path': 'slme_range_equity', 'range_equity': eq,
                        'style_posterior': styles,
                        'scope': 'S55 rules with a frozen SLME population prior and fitted style likelihoods'}
        return result
