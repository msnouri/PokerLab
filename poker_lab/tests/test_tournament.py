import unittest

from pokerlab.agent import Agent, Observation
from pokerlab.engine import play_hand
from pokerlab.strategies import baseline_strategies, selectable_strategies
from pokerlab.tournament import LEVELS, PAYOUTS, Structure, call_check, icm, run_sng


def jam_spot(stacks, hero_stack, pot, to_call, bets, history):
    return Observation(('As', 'Kd'), (), 1, len(stacks), 2, hero_stack, 100, pot, to_call, bets[1], None, None,
                       .2, 1, False, False, tournament=True, remaining=len(stacks), history=history,
                       stacks=tuple(stacks), bets=tuple(bets), payouts=(.65, .35))


class IcmTests(unittest.TestCase):
    def test_known_values(self):
        for value in icm([1000, 1000, 1000], (.65, .35)):
            self.assertAlmostEqual(value, 1 / 3)
        self.assertEqual([round(x, 4) for x in icm([2000, 1000, 0], (.65, .35))], [.55, .45, 0.])
        self.assertEqual(icm([3000, 0, 0], (.65, .35)), [.65, .175, .175])
        self.assertAlmostEqual(sum(icm([500, 1200, 900, 3000, 100, 1300], (.65, .35))), 1)
        self.assertEqual(icm([1500], (1.,)), [1.])

    def test_bubble_call_needs_more_than_chips(self):
        # Three left, two paid. The big stack jams from the small blind and the
        # short stack has folded, so calling off on the bubble costs prize money.
        history = ((2, 0, 'fold', 0, 100, 150, 0, 600, 3), (0, 0, 'allin', 5400, 50, 150, 0, 5350, 2))
        o = jam_spot([0, 2900, 600], 2900, 5500, 2900, [5400, 100, 0], history)
        check = call_check(o)
        self.assertIsNotNone(check)
        self.assertAlmostEqual(check['chip_required'], 2900 / 6000)
        self.assertGreater(check['required'], check['chip_required'] + .15)
        self.assertLess(check['lose'], check['fold'])
        self.assertLess(check['fold'], check['win'])
        self.assertEqual(check['villain'], 0)
        self.assertIsNone(call_check(Observation(('As', 'Kd'), (), 1, 6, 2, 1000, 20, 30, 10, 10, None, None,
                                                 .2, 0, False, False)))

    def test_structure(self):
        s = Structure(6, 'turbo')
        self.assertEqual((s.start, s.hands_per_level, s.payouts), (1500, 8, (.65, .35)))
        self.assertEqual(s.blinds(1), LEVELS[0])
        self.assertEqual(s.blinds(9), LEVELS[1])
        self.assertEqual(s.hands_left_in_level(8), 1)
        with self.assertRaises(ValueError):
            Structure(7)
        self.assertEqual(PAYOUTS[2], (1.,))


class SitAndGoTests(unittest.TestCase):
    def test_tournaments_finish_with_every_place_and_the_whole_pool_paid(self):
        registry = {s.id: s for s in selectable_strategies()}
        lineup = [registry['T06']] + baseline_strategies('mixed')[:5]
        for seed in range(3):
            result = run_sng(lineup, seed, Structure(6, 'hyper'))
            self.assertAlmostEqual(sum(result['shares']), 1)
            self.assertIn(result['place'], range(1, 7))
            self.assertEqual(run_sng(lineup, seed, Structure(6, 'hyper'))['shares'], result['shares'])

    def test_icm_policy_is_in_scope_only_in_tournaments(self):
        registry = {s.id: s for s in selectable_strategies()}
        t06, s55 = registry['T06'], registry['S55']
        paths = set()
        for seed in range(30):
            table = [s55] * 6
            table[seed % 6] = t06
            result = play_hand(table, [300] * 6, 20, 80_000 + seed, tournament=True, payouts=(.65, .35))
            self.assertEqual(sum(result['net']), 0)
            paths.update(result['seat_modes'][seed % 6])
        self.assertIn('icm_jam', paths)
        cash = play_hand([t06] + [s55] * 5, [300] * 6, 20, 81_000)
        self.assertTrue(all(m.startswith('fallback_') for m in cash['seat_modes'][0]))


if __name__ == '__main__':
    unittest.main()
