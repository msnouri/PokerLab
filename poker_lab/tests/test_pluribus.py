import random
import unittest
from collections import deque

from pokerkit import NoLimitTexasHoldem

from pokerlab import pluribus
from pokerlab.agent import CARD_TEXT, Agent
from pokerlab.engine import AUTOMATIONS, PK_CARDS
from pokerlab.strategies import selectable_strategies

REGISTRY = {s.id: s for s in selectable_strategies()}


class PluribusTests(unittest.TestCase):
    def test_policies_see_what_pokerkit_computes(self):
        """Pots, prices, legal raises, stacks and the player to act in 200 of the hands."""
        for h in random.Random(3).sample(range(pluribus.count()), 200):
            cards = [CARD_TEXT[c] for c in pluribus._hands()['cards'][h] if c != pluribus.NONE]
            state = NoLimitTexasHoldem.create_state(AUTOMATIONS, True, 0, (50, 100), 100, [10_000] * 6, 6)
            state.deck_cards = deque(PK_CARDS[c] for c in cards + [c for c in CARD_TEXT if c not in cards])
            for i in range(6):
                state.deal_hole(2, i)
            for d in pluribus.decisions([h]):
                o, can = d.observation, state.can_complete_bet_or_raise_to()
                self.assertEqual((o.seat, o.pot, o.to_call, list(o.stacks), list(o.bets), o.active, len(o.board)),
                                 (state.actor_index, state.total_pot_amount, state.checking_or_calling_amount,
                                  list(state.stacks), list(state.bets), sum(state.statuses), sum(map(len, state.board_cards))))
                self.assertEqual((o.min_raise_to, o.max_raise_to),
                                 (state.min_completion_betting_or_raising_to_amount,
                                  state.max_completion_betting_or_raising_to_amount) if can else (None, None))
                self.assertEqual(list(o.hole), [repr(c) for c in state.hole_cards[o.seat]])
                if d.action == 'raise':
                    state.complete_bet_or_raise_to(d.amount)
                elif d.action == 'fold':
                    state.fold()
                else:
                    state.check_or_call()
            self.assertFalse(state.status)  # nobody is left to act

    def test_the_comparison_counts_every_decision_once(self):
        result = pluribus.compare(['S55'], range(0, 10_000, 200))
        total = sum(len(list(pluribus.decisions([h]))) for h in range(0, 10_000, 200))
        everything = result['spots']['all']
        self.assertEqual(everything['S55']['decisions'], total)
        self.assertEqual(everything['Professionals']['decisions'] + everything['Pluribus']['decisions'], total)
        for row in result['spots'].values():
            for shares in row.values():
                self.assertAlmostEqual(shares['fold'] + shares['call'] + shares['raise'], 1, places=3)

    def test_t10_calls_where_strong_players_call(self):
        """T10 used to raise or fold nearly every flop bet: it called 18 % of them, Pluribus and the professionals 45 %."""
        agent, calls, bets = Agent(REGISTRY['T10']), 0, 0
        rng = random.Random(1)
        for d in pluribus.decisions(range(0, 10_000, 8)):
            if len(d.observation.board) == 3 and d.observation.to_call:
                calls += agent.decide(d.observation, rng.random())[0] == 'call'
                bets += 1
        self.assertGreater(bets, 300)
        self.assertGreater(calls / bets, .3)
