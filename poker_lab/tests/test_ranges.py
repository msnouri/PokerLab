import itertools
import json
import unittest

import eval7
import numpy as np

from pokerlab.agent import Agent, CARD_TEXT, ECARDS, Observation, equity
from pokerlab.engine import play_hand
from pokerlab.ranges import (ASSET, CLASS_COMBOS, COMBOS, COMBO_CARDS, CARD_INDEX, POST_ACTIONS, PRE_ACTIONS,
                             board_features, class_index, class_name, class_weights, dead_mask, equity_vs, estimate,
                             group, hero_equity, model, range_width)
from pokerlab.strategies import selectable_strategies, baseline_strategies

OPEN = ((2, 0, 'fold', 0, 20, 30, 0, 2000, 6), (3, 0, 'fold', 0, 20, 30, 0, 2000, 5),
        (4, 0, 'fold', 0, 20, 30, 0, 2000, 4), (5, 0, 'raise', 50, 20, 30, 0, 2000, 3),
        (0, 0, 'fold', 0, 40, 80, 1, 1990, 3))


def exact(hole, board, weights):
    """Brute-force weighted equity, enumerating every runout and combo."""
    dead = {CARD_INDEX[c] for c in hole + board}
    rest = [i for i in range(52) if i not in dead]
    me = [ECARDS[c] for c in hole]
    base = [ECARDS[c] for c in board]
    num = den = 0.
    for k in np.flatnonzero(weights > 0):
        a, b = COMBOS[k]
        runs = itertools.combinations([i for i in rest if i not in (a, b)], 5 - len(board))
        s = n = 0
        for run in runs:
            full = base + [ECARDS[CARD_TEXT[i]] for i in run]
            x, y = eval7.evaluate(me + full), eval7.evaluate([*COMBO_CARDS[k], *full])
            s += 1 if x > y else .5 if x == y else 0
            n += 1
        num += weights[k] * s / n
        den += weights[k]
    return num / den


class ModelTests(unittest.TestCase):
    def test_asset_is_a_proper_probability_table(self):
        data = json.loads(ASSET.read_text())
        self.assertEqual(data['schema_version'], 1)
        self.assertGreater(data['meta']['decisions'], 500_000)
        m = model()
        for table in m.pre.values():
            self.assertEqual(table.shape, (169, len(PRE_ACTIONS)))
            np.testing.assert_allclose(table.sum(axis=1), 1, atol=1e-3)
        for table in m.post.values():
            self.assertEqual(table.shape, (20, len(POST_ACTIONS)))
            np.testing.assert_allclose(table.sum(axis=1), 1, atol=1e-3)

    def test_classes_match_the_gui_grid(self):
        self.assertEqual(class_name(class_index('As', 'Ah')), 'AA')
        self.assertEqual(class_name(class_index('Ks', 'As')), 'AKs')
        self.assertEqual(class_name(class_index('Kd', 'As')), 'AKo')
        self.assertEqual(class_index('Ks', 'As'), 1)       # row A, column K: suited above the diagonal
        self.assertEqual(class_index('Kd', 'As'), 13)      # row K, column A: offsuit below it
        self.assertEqual(CLASS_COMBOS.sum(), 1326)
        self.assertEqual([group(s, 6) for s in range(6)], [4, 5, 0, 1, 2, 3])
        self.assertEqual([group(s, 2) for s in range(2)], [5, 3])

    def test_opening_and_betting_make_ranges_stronger(self):
        prior = estimate((), 6, 20, ('2c', '3d'), (), [5])[5]
        opened = estimate(OPEN, 6, 20, ('2c', '3d'), (), [5])[5]
        self.assertAlmostEqual(opened.sum(), 1)
        aa, junk = class_index('As', 'Ah'), class_index('7s', '2h')
        grid = class_weights(opened)
        self.assertGreater(grid[aa], .8)
        self.assertLess(grid[junk], .1)
        self.assertLess(range_width(opened), range_width(prior))
        folded = estimate(OPEN, 6, 20, ('2c', '3d'), ())
        self.assertNotIn(2, folded)
        self.assertNotIn(0, folded)
        self.assertTrue((opened[dead_mask(('2c', '3d'))] == 0).all())

    def test_board_features_bands_and_draws(self):
        features, live = board_features(('Kd', '7c', '2s'))
        self.assertEqual(live.sum(), 1176)
        def feature(a, b):
            k = COMBOS.index(tuple(sorted((CARD_INDEX[a], CARD_INDEX[b]))))
            return features[k]
        self.assertGreater(feature('Kh', 'Ks') // 2, feature('Qh', 'Jh') // 2)   # set beats nothing
        self.assertEqual(feature('Kh', 'Ks') // 2, 9)
        flush_draw, _ = board_features(('Kd', '7d', '2s'))
        k = COMBOS.index(tuple(sorted((CARD_INDEX['Ad'], CARD_INDEX['5d']))))
        self.assertEqual(flush_draw[k] % 2, 1)
        river, _ = board_features(('Kd', '7d', '2s', '9h', '3c'))
        self.assertTrue((river % 2 == 0).all())


class EquityTests(unittest.TestCase):
    def test_heads_up_matches_enumeration(self):
        hole, board = ('Kh', 'Jh'), ('Kd', '7c', '2s', '9h')
        w = estimate(OPEN, 6, 20, hole + board, board, [5])[5]
        truth = exact(hole, board, w)
        self.assertAlmostEqual(equity_vs(hole, board, [w], 1200, 3), truth, delta=.03)
        river = board + ('3d',)
        w5 = estimate(OPEN, 6, 20, hole + river, river, [5])[5]
        self.assertAlmostEqual(equity_vs(hole, river, [w5]), exact(hole, river, w5), places=12)

    def test_river_preserves_skew_ties_blockers_and_small_weights(self):
        hole, board = ('Kh', 'Jh'), ('Kd', '7c', '2s', '9h', '3d')
        def index(a, b):
            return COMBOS.index(tuple(sorted((CARD_INDEX[a], CARD_INDEX[b]))))
        w = np.zeros(1326)
        win, loss, tie = index('Qs', 'Qc'), index('Ac', 'As'), index('Kc', 'Jc')
        w[win], w[loss], w[tie] = 9., 1., 2.
        w[index('Kd', 'Qs')] = w[index('Jh', 'Ad')] = 10000.
        before = w.copy()
        self.assertAlmostEqual(equity_vs(hole, board, [w]), 10 / 12, places=14)
        np.testing.assert_array_equal(w, before)
        w[loss], w[win] = 9., 1.
        self.assertAlmostEqual(equity_vs(hole, board, [7*w], seed=42), 2 / 12, places=14)
        w[loss], w[tie], w[win] = 1., 0., 1e-6
        self.assertAlmostEqual(equity_vs(hole, board, [w]), 1 / 1000001, places=14)

    def test_invalid_or_blocked_river_ranges_are_rejected(self):
        hole, board = ('Kh', 'Jh'), ('Kd', '7c', '2s', '9h', '3d')
        for w in (np.zeros(1326), dead_mask(hole + board).astype(float), np.ones(1325),
                  np.full(1326, np.nan), np.full(1326, np.inf), -np.ones(1326)):
            with self.assertRaises(ValueError):
                equity_vs(hole, board, [w])

    def test_calibration_hand_99_before_the_final_call(self):
        # Only the public prefix and hero's cards. No opponent cards or future action.
        history = ((1, 0, 'raise', 49, 10, 30, 0, 1990, 2), (0, 0, 'call', 29, 29, 69, 1, 1980, 2),
                   (0, 1, 'check', 0, 0, 98, 0, 1951, 2), (1, 1, 'check', 0, 0, 98, 0, 1951, 2),
                   (0, 2, 'raise', 67, 0, 98, 0, 1951, 2), (1, 2, 'call', 67, 67, 165, 1, 1951, 2),
                   (0, 3, 'check', 0, 0, 232, 0, 1884, 2), (1, 3, 'raise', 150, 0, 232, 0, 1884, 2))
        o = Observation(('As', '4s'), ('9d', 'Ad', 'Kd', 'Th', 'Qc'), 0, 2, 2, 1884,
                        20, 382, 150, 0, 300, 1884, 0., 1, False, True, history=history)
        self.assertAlmostEqual(hero_equity(o), .244517231731513, places=12)
        self.assertLess(hero_equity(o), 150 / 532)
        registry = {s.id: s for s in selectable_strategies()}
        for policy in ('T05', 'T06', 'T07'):
            self.assertEqual(Agent(registry[policy]).decide(o), ('fold', 0))
        from pokerlab.research.style_ranges import library, profile
        posterior, _ = library().posterior(dict(history=history, board=o.board,
                                              known=o.hole + o.board, opponent=1), profile()['weights'])
        agent = Agent(registry['T08'])
        agent.decide(o)
        self.assertAlmostEqual(agent.last_details['range_equity'], exact(o.hole, o.board, posterior), places=12)

    def test_multiway_sampler_is_seeded_and_sane(self):
        hole, board = ('As', 'Ad'), ('Kd', '7c', '2s')
        prior = (~dead_mask(hole + board)).astype(float)
        prior /= prior.sum()
        a = equity_vs(hole, board, [prior, prior], 800, 11)
        self.assertEqual(a, equity_vs(hole, board, [prior, prior], 800, 11))
        self.assertAlmostEqual(a, equity(('Ad', 'As'), board, 2), delta=.08)

    def test_hero_equity_falls_back_to_random_hands_before_anyone_acts(self):
        o = Observation(('As', 'Kd'), (), 2, 6, 6, 2000, 20, 30, 20, 0, 40, 2000, .4, 0, False, False)
        self.assertEqual(hero_equity(o), equity(('As', 'Kd'), (), 5))
        o2 = Observation(('7s', '2d'), (), 1, 6, 2, 1980, 20, 80, 30, 20, 100, 2000, .2, 1, False, False, history=OPEN)
        self.assertLess(hero_equity(o2), equity(('2d', '7s'), (), 1))

    def test_range_aware_policy_plays_legally_and_reproducibly(self):
        registry = {s.id: s for s in selectable_strategies()}
        field = baseline_strategies('mixed')[:5]
        for seed in range(12):
            table = field[:seed % 6] + [registry['T05']] + field[seed % 6:]
            a = play_hand(table, [2000] * 6, 20, 70_000 + seed)
            b = play_hand(table, [2000] * 6, 20, 70_000 + seed)
            self.assertEqual(a['net'], b['net'])
            self.assertEqual(sum(a['net']), 0)


class ValidationRecordTests(unittest.TestCase):
    def test_recorded_validation_shows_the_documented_gain(self):
        from pokerlab.range_fit import RESULTS
        data = json.loads((RESULTS / 'validation.json').read_text())
        bits = data['information_bits']
        self.assertGreater(bits['river']['mean'], bits['preflop']['mean'])
        self.assertGreater(bits['preflop']['mean'], 1)
        facing = data['equity_error']['facing_a_bet']
        self.assertLess(abs(facing['range_bias']), abs(facing['random_bias']))
        self.assertGreater(facing['improvement'] - facing['improvement_ci95'], 0)
        for street in data['coverage'].values():
            self.assertAlmostEqual(street['inside_90_percent_range'], .9, delta=.04)


if __name__ == '__main__':
    unittest.main()
