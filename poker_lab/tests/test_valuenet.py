import contextlib
import gc
import io
import json
import random
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest import mock

import numpy as np

from pokerlab.agent import CARD_TEXT, ECARDS, Agent, Observation, equity
from pokerlab.engine import AUTOMATIONS, PK_CARDS, play_hand
from pokerlab.library import learned
from pokerlab.ranges import class_index, class_name
from pokerlab.strategies import baseline_strategies, selectable_strategies
from pokerlab.tournament import icm
from pokerlab.valuenet import features as F
from pokerlab.valuenet import native
from pokerlab.valuenet.net import DEEP, HERE, MARGINS, MIXED, near_best, network, room

REGISTRY = {s.id: s for s in selectable_strategies()}
COMBOS = np.array([6 if len(class_name(c)) == 2 else 4 if class_name(c)[2] == 's' else 12 for c in range(169)]) / 1326
SHOVEY = [REGISTRY[f'S{i:02d}'] for i in range(1, 81, 3)] + baseline_strategies('mixed')


def observation(raw, **changes):
    return Observation(**{k: tuple(v) if isinstance(v, list) else v for k, v in {**raw, **changes}.items()})


def opening(seat, players=6, depth=100, hole=('As', 'Kd'), **changes):
    """Everyone in front of `seat` has folded. Seat 0 is the small blind (the big blind heads-up)."""
    bb = 20
    small, big = (0, 1) if players > 2 else (1, 0)
    bets = [0] * players
    bets[small], bets[big] = bb // 2, bb
    stacks = [depth * bb - b for b in bets]
    acted = [s for s in list(range(2, players)) + [0, 1] if players > 2][:0 if players == 2 else (seat - 2) % players]
    history = tuple((s, 0, 'fold', 0, bb - bets[s], 30, 0, stacks[s], players - k) for k, s in enumerate(acted))
    return Observation(hole, (), seat, players, players - len(acted), stacks[seat], bb, 30, bb - bets[seat], bets[seat],
                       2 * bb, depth * bb, seat / max(1, players - 1), 0, False, False, history=history,
                       stacks=tuple(stacks), bets=tuple(bets), **changes)


def shares(o, soft=False):
    """How often T10, or T11 when `soft`, raises, calls and folds over all 1,326 hands in this spot."""
    p = COMBOS @ learned.preflop_choices(o, soft)[2]
    return float(p[2:].sum()), float(p[1]), float(p[0])


class ValueNetworkTests(unittest.TestCase):
    def test_every_action_is_legal_and_chips_are_conserved(self):
        rng = random.Random(4)  # the engine raises on an illegal action or a chip that goes missing
        for hand in range(60):
            n = rng.choice((2, 3, 4, 6))
            table = [REGISTRY[rng.choice(('T10', 'T11', 'T12', 'S55'))] for _ in range(n)]
            pay = rng.choice(((), (), (.65, .35), (1.,)))
            result = play_hand(table, [20 * rng.randint(3, 220) for _ in range(n)], 20, 40_000 + hand, payouts=pay,
                               tournament=bool(pay))
            self.assertEqual(sum(result['net']), 0)

    def test_t11_takes_the_best_action_and_t10_stays_close_to_it(self):
        result = play_hand([REGISTRY['S55']] * 6, [2000] * 6, 20, 77, trace=True)
        for raw in result['observations']:
            o = observation(raw)
            for sid, soft in (('T10', False), ('T11', True)):
                agent = Agent(REGISTRY[sid])
                action, amount = agent.decide(o, .5)
                rows = agent.last_details['values']
                self.assertEqual({r['value'] for r in rows if r['action'] == 'fold'} or {0.}, {0.})
                self.assertAlmostEqual(sum(r['probability'] for r in rows), 1, places=6)
                best = max(r['value'] for r in rows)
                slack = 0 if soft else room(best, (o.pot + o.to_call) / o.big_blind, 0) + 1e-6
                self.assertTrue(all(r['value'] >= best - slack for r in rows if r['probability'] > 0))
                if learned.share_of(rows, action, amount) >= .1:
                    self.assertEqual(learned.action_loss(o, action, amount, soft), 0)
                for r in rows:
                    self.assertGreaterEqual(learned.action_loss(o, r['action'], r['raise_to'] or 0, soft), 0)

    def test_t10_follows_the_balanced_player_until_it_knows_the_others(self):
        values = np.array([[0., .1, -9., .2, -9., .12, -9., -9., -9.]])
        mix = np.array([[.5, .3, 0., .2, 0., 0., 0., 0., 0.]])
        most, known = MARGINS
        self.assertAlmostEqual(room(2., 1., 1.), 3 * known)
        self.assertAlmostEqual(room(-1., 1., .5), 2 * known)
        self.assertAlmostEqual(room(2., 1., 0.), 3 * most)
        pot = .12 / known - .2  # the best action may be ahead by .12 and no more
        np.testing.assert_allclose(near_best(values, mix, pot, 1.), [[0., .6, 0., .4, 0., 0., 0., 0., 0.]])
        np.testing.assert_allclose(near_best(values, mix, pot, .5), mix)
        np.testing.assert_allclose(near_best(values, mix[:, ::-1], 0., 1.), np.eye(9)[[3]])  # nothing left of the mix
        o = opening(2)
        for reads, seen in (((), 0), ((75, 60, 2, 1, 60, 1, 12, 20, 80, 2, 80, 4, 60, 30), .75)):
            met = observation(o.__dict__, reads=(reads,) * 6 if reads else ())
            legal, q, p, _ = learned.preflop_choices(met)
            self.assertAlmostEqual(F.familiarity(F.features(met)[0]), seen)
            balanced, best = learned.preflop_mix(met), q.max(1)
            same = np.abs(p - balanced).max(1) < 1e-9
            kept = np.where(balanced > 0, q, np.inf).min(1) >= best - room(best, (o.pot + o.to_call) / o.big_blind, seen)
            np.testing.assert_array_equal(same[kept], True)
            self.assertGreater(COMBOS[same].sum(), .5 if seen else .95)
            self.assertEqual({k for k in range(9) if p[:, k].any()} - set(legal), set())

    def test_t10_and_t12_do_not_go_all_in_for_many_times_the_pot(self):
        seen = set()
        for hand in range(25):
            for raw in play_hand([REGISTRY['S55']] * 6, [1500] * 6, 20, 300 + hand, trace=True)['observations']:
                o = observation(raw)
                pot, folded = o.pot + o.to_call, {r[0] for r in o.history if r[2] == 'fold'}
                sizes, every = ({r['raise_to'] for r in learned.choices(o, soft) if r['action'] == 'raise'} for soft in (0, 1))
                if 8 in F.menu(o):
                    deep = F.effective(o, folded) > DEEP * pot
                    self.assertEqual(o.max_raise_to in sizes, not deep)
                    self.assertFalse(deep and o.max_raise_to in {r['raise_to'] for r in learned.action_mix(o)})
                    self.assertIn(o.max_raise_to, every)
                    seen.add((bool(o.board), deep))
        self.assertLessEqual({(False, True), (False, False), (True, False)}, seen)

    def test_a_record_makes_t10_leave_the_mix_sooner_and_does_not_reach_t12(self):
        o = opening(5)
        self.assertEqual(F.familiarity(F.features(o)[0]), 0)
        reads = tuple((75, 20, 15, 3, 60, 10, 12, 60, 80, 8, 8, 60, 24, 6) if s < 2 else F.NO_READS for s in range(6))
        known = observation(o.__dict__, reads=reads)
        self.assertAlmostEqual(F.familiarity(F.features(known)[0]), .75)  # only the blinds are still in the hand
        self.assertLess(room(1., 1., .75), room(1., 1., 0.))
        np.testing.assert_array_equal(learned.preflop_mix(known), learned.preflop_mix(o))
        self.assertEqual(learned.action_mix(known), learned.action_mix(o))

    def test_opening_ranges_are_ordered_like_poker(self):
        played = [1 - shares(opening(seat))[2] for seat in (2, 5)]
        self.assertTrue(.08 < played[0] < .4 and played[0] + .05 < played[1] < .8, played)
        _, q, _, unit = learned.preflop_choices(opening(2))
        self.assertEqual(unit, 'bb')
        value = {class_name(c): q[c][1:6].max() for c in range(169)}
        self.assertEqual(max(value, key=value.get), 'AA')
        for better, worse in (('AA', 'TT'), ('AKs', 'AJo'), ('AKo', 'K9o'), ('77', '72o'), ('KQs', 'J4o')):
            self.assertGreater(value[better], value[worse], (better, worse))
        self.assertLess(value['72o'], 0)
        self.assertGreater(learned.action_loss(opening(2, hole=('As', 'Ad')), 'fold'), 1)
        self.assertGreater(learned.action_loss(opening(2, hole=('7s', '2d')), 'raise', 60), 0)

    def test_records_of_earlier_hands_change_the_plan(self):
        # Two blinds who folded to nearly everything in 300 hands, against two who never folded.
        tight = (300, 24, 15, 3, 60, 10, 12, 60, 80, 8, 8, 60, 24, 6)
        station = (300, 240, 9, 3, 60, 5, 12, 10, 300, 20, 260, 14, 240, 150)
        o = opening(5)
        plans = [learned.preflop_choices(observation(o.__dict__, reads=(r, r) + (F.NO_READS,) * 4))
                 for r in (tight, station, F.NO_READS)]
        for one, two in ((0, 1), (0, 2), (1, 2)):
            self.assertGreater(COMBOS @ np.abs(plans[one][2] - plans[two][2]).sum(1) / 2, .05)
        # Against players who call with anything, strong hands win more than against players who fold.
        aces = [class_name(c) for c in range(169)].index('AA')
        self.assertGreater(plans[1][1][aces][1:6].max(), plans[0][1][aces][1:6].max() + 2)

    def test_the_exploiter_plays_more_hands_and_every_size(self):
        for seat in (2, 5):
            self.assertLess(shares(opening(seat), soft=True)[2], shares(opening(seat))[2])
        o = opening(2, hole=('As', 'Ad'))
        sizes = {soft: {r['name'] for r in learned.action_values(o, soft)} for soft in (False, True)}
        self.assertEqual(sizes[True] - sizes[False], {'call'})
        self.assertLess(learned.action_loss(o, 'raise', 145), 5)  # large raises by others are judged by their own value

    def test_missing_public_facts_fall_back(self):
        o = observation(opening(2).__dict__, stacks=(), bets=(), history=())
        for sid in ('T10', 'T12'):
            agent = Agent(REGISTRY[sid])
            self.assertIn(agent.decide(o, .5)[0], ('fold', 'call', 'raise'))
            self.assertEqual(agent.last_details['policy_path'], 'fallback_stacks_unknown')
        self.assertIsNone(learned.action_loss(o, 'fold'))

    def test_the_balanced_player_mixes_and_the_draw_picks_from_the_mix(self):
        agent = Agent(REGISTRY['T12'])
        o = opening(5, hole=('9s', '8d'))
        rows = learned.action_mix(o)
        self.assertAlmostEqual(sum(r['probability'] for r in rows), 1, places=6)
        seen = {}
        for k in range(200):
            action = agent.decide(o, (k + .5) / 200)
            seen[action] = seen.get(action, 0) + 1 / 200
        self.assertEqual(agent.last_details['distribution'], rows)
        for r in rows:
            self.assertAlmostEqual(seen.get((r['action'], r['raise_to'] or 0), 0), r['probability'], delta=.011)
        p = learned.preflop_mix(opening(2))
        names = [class_name(c) for c in range(169)]
        self.assertGreater(p[names.index('AA'), 1:].sum(), .99)
        self.assertGreater(p[names.index('72o'), 0], .95)
        opened, button = (float((COMBOS[:, None] * learned.preflop_mix(opening(seat)))[:, 1:].sum()) for seat in (2, 5))
        self.assertTrue(.08 < opened < .3 and opened + .1 < button < .75, (opened, button))

    def test_prizes_use_their_own_network(self):
        o = opening(2, depth=12, payouts=(.65, .35))
        rows = learned.action_values(o)
        self.assertEqual({r['unit'] for r in rows}, {'prize'})
        self.assertTrue(all(abs(r['value']) < 1 for r in rows))
        self.assertEqual(learned.action_values(opening(1, players=2, payouts=(1.,)))[0]['unit'], 'bb')

    def test_weights_are_small_and_documented(self):
        for name, inputs in (('weights.npz', F.CASH), ('exploiter.npz', F.CASH), ('balanced.npz', F.CASH),
                             ('tournament.npz', F.DENSE), ('exploiter_prizes.npz', F.DENSE), ('balanced_prizes.npz', F.DENSE)):
            net = network(name)
            self.assertLess(Path(HERE, name).stat().st_size, 2_500_000)
            self.assertGreater(net.meta['states'], 1_000_000)
            self.assertEqual(net.inputs, inputs)


@unittest.skipUnless(native.compiler(), 'needs a C compiler')
class NativeSimulatorTests(unittest.TestCase):
    """sim.c is only used for training, so it has to agree with the engine and policies the app uses."""

    def test_hand_values_order_like_eval7(self):
        import eval7
        rng, lib = random.Random(5), native.lib()
        for count in (5, 6, 7):
            values = []
            for _ in range(3000):
                cards = rng.sample(range(52), count)
                values.append((lib.api_eval(native._ptr(np.array(cards, dtype=np.uint8)), count),
                               eval7.evaluate([ECARDS[CARD_TEXT[c]] for c in cards])))
            values.sort()
            for (a, x), (b, y) in zip(values, values[1:]):
                self.assertTrue((a == b) == (x == y) and x <= y)

    def test_random_hands_replay_like_pokerkit(self):
        from pokerkit import NoLimitTexasHoldem
        odd_chips = 0
        for seed in range(400):
            rng = random.Random(seed)
            n, bb, low = rng.randint(2, 6), 20, rng.choice((5, 40, 400))
            stacks = [rng.randint(low, low * rng.choice((2, 20))) for _ in range(n)]
            state = NoLimitTexasHoldem.create_state(AUTOMATIONS, True, 0, (bb // 2, bb), bb, stacks, n)
            order = list(CARD_TEXT)
            rng.shuffle(order)
            state.deck_cards = deque(PK_CARDS[c] for c in order)
            for i in range(n):
                state.deal_hole(2, i)
            history, steps, wild = [], [], rng.random()
            while state.status:
                can = state.can_complete_bet_or_raise_to()
                lo, hi = (state.min_completion_betting_or_raising_to_amount,
                          state.max_completion_betting_or_raising_to_amount) if can else (-1, -1)
                call, who, x = state.checking_or_calling_amount, state.actor_index, rng.random()
                steps.append((who, call, state.total_pot_amount, lo, hi))
                if can and x < .25 + .3 * wild:
                    amount = rng.choice((lo, hi, rng.randint(lo, hi), min(hi, lo * 2)))
                    state.complete_bet_or_raise_to(amount)
                    history.append((who, 0, 'raise', amount))
                elif call and x > .85:
                    state.fold()
                    history.append((who, 0, 'fold', 0))
                else:
                    state.check_or_call()
                    history.append((who, 0, 'call', 0))
            board = [repr(c) for cards in state.board_cards for c in cards]
            board += [c for c in order[2 * n:] if c not in board][:5 - len(board)]
            count, got, final = native.replay(stacks, bb, [order[2 * i:2 * i + 2] for i in range(n)], board, history)
            self.assertEqual([tuple(map(int, g)) for g in got], steps)
            self.assertEqual(int(final.sum()), sum(state.stacks))
            gap = max(abs(int(a) - b) for a, b in zip(final, state.stacks))
            self.assertLessEqual(gap, 2)  # who gets the odd chip of a split pot may differ
            odd_chips += gap > 0
        self.assertLessEqual(odd_chips, 4)

    def test_heuristic_opponents_decide_as_in_python(self):
        rng = random.Random(3)
        pool = SHOVEY + [REGISTRY['T02'], REGISTRY['T03']]
        checked = 0
        for hand in range(100):
            n = rng.choice((2, 3, 6))
            result = play_hand([rng.choice(pool) for _ in range(n)], [20 * rng.randint(5, 200) for _ in range(n)], 20,
                               500_000 + hand, trace=True, tournament=rng.random() < .2)
            for raw in result['observations']:
                o, s, draw = observation(raw), rng.choice(pool), rng.random()
                action, amount = Agent(s).decide(o, draw)
                eq = equity(tuple(sorted(o.hole)), o.board, o.active - 1)
                self.assertEqual(native.decide(s, o, eq, draw), (action, amount if action == 'raise' else 0), s.id)
                checked += 1
        self.assertGreater(checked, 300)

    def test_features_match_the_python_twin(self):
        rng = random.Random(8)
        sampled = [191, 192, 193, 194]  # Monte Carlo estimates, compared on average
        gaps = []
        for hand in range(60):
            n, bb = rng.choice((2, 3, 4, 5, 6)), rng.choice((20, 50, 150))
            stacks = [bb * rng.randint(3, 200) for _ in range(n)]
            pay = rng.choice(((), (.65, .35), (1.,)))
            result = play_hand([rng.choice(SHOVEY) for _ in range(n)], stacks, bb, 700_000 + hand, trace=True,
                               payouts=pay)
            reads = [tuple(60 * (k == 0) + rng.randint(0, 60) for k in range(14)) for _ in range(n)]
            used = set(result['board']).union(*result['holes'])
            board = result['board'] + [c for c in CARD_TEXT if c not in used][:5 - len(result['board'])]
            for raw in result['observations']:
                o = observation(raw, reads=tuple(reads))
                seat, x, mask, amounts, unit = native.features_at(stacks, bb, result['holes'], board, o.history,
                                                                  reads + [F.NO_READS] * (6 - n), pay)
                y, cls = F.features(o)
                self.assertEqual((seat, cls), (o.seat, class_index(*o.hole)))
                exact = np.delete(np.arange(F.DENSE), sampled)
                np.testing.assert_allclose(x[exact], y[exact], atol=2e-6)
                self.assertEqual(F.menu(o), {k: int(amounts[k]) for k in range(9) if mask >> k & 1})
                self.assertAlmostEqual(unit / F.unit(o), 1, places=6)
                if o.board:
                    gaps.append((x - y)[sampled])
        self.assertLess(np.abs(np.mean(gaps, axis=0)).max(), .01)
        self.assertLess(np.abs(gaps).max(), .15)

    def test_network_and_icm_match_numpy(self):
        import ctypes
        net = network('weights.npz')
        twin = native.NativeNet(net.w)
        x = np.zeros(native.DENSE, dtype=np.float32)
        x[:net.inputs] = np.random.default_rng(1).random(net.inputs)
        q = np.zeros(native.NACT, dtype=np.float32)
        native.lib().api_forward(ctypes.byref(twin.struct), native._ptr(x), 17, native._ptr(q))
        np.testing.assert_allclose(q, net.values(x[:net.inputs], 17), atol=1e-4)
        for stacks in ([1500] * 6, [100, 2000, 3000, 900], [5000, 4000], [10, 20, 8970]):
            for i, share in enumerate(icm(stacks, (.65, .35))):
                self.assertAlmostEqual(native.table_value(None, stacks, i, 3, 'turbo', (.65, .35)), share, places=9)

    def test_policies_keep_their_weights_alive(self):
        w = network('weights.npz').w
        kept = native.net_policy(native.NativeNet(w))
        expected = native.match(kept, [kept], 2, 100, 500, 5)
        copies = native.array([native.net_policy(native.NativeNet({k: v.copy() for k, v in w.items()}))])
        gc.collect()
        junk = [np.random.rand(256, 256).astype(np.float32) for _ in range(50)]
        self.assertTrue(np.array_equal(native.match(kept, [copies[0]], 2, 100, 500, 5), expected))
        self.assertEqual(len(junk), 50)

    def test_native_results_agree_with_the_benchmark(self):
        path = Path(__file__).resolve().parents[1] / 'library_results' / 'benchmark.json'
        official = json.loads(path.read_text())['results']['heads_up_100bb_vs_S55']['T03']
        s55, t03 = (native.policy(REGISTRY[k]) for k in ('S55', 'T03'))
        gap = (native.match(t03, [s55], 2, 100, 60_000, 7) - native.match(s55, [s55], 2, 100, 60_000, 7)).mean(1) * 100
        error = 1.96 * gap.std() / len(gap) ** .5
        self.assertLess(abs(gap.mean() - official['paired_vs_S55_bb_per_100']), official['paired_ci95'] + error)

    def test_t10_to_t12_act_the_same_in_both_languages(self):
        rng, seen = random.Random(6), {'T10': [], 'T11': [], 'T12': []}
        nets = {name: native.NativeNet(network(name).w, fold=name not in ('weights.npz', 'exploiter.npz')) for name in
                ('weights.npz', 'exploiter.npz', 'balanced.npz', 'tournament.npz', 'exploiter_prizes.npz', 'balanced_prizes.npz')}
        for hand in range(12):
            pay = (.65, .35) if hand % 2 else ()
            values, bots, mix = (nets[k] for k in (('tournament.npz', 'exploiter_prizes.npz', 'balanced_prizes.npz') if pay else
                                                   ('weights.npz', 'exploiter.npz', 'balanced.npz')))
            policy = {'T10': native.net_policy(values, base=mix), 'T11': native.net_policy(bots, soft=True),
                      'T12': native.average_policy(mix)}
            reads = tuple(tuple(60 * (k == 0) + rng.randint(0, 60) for k in range(14)) if hand % 3 else F.NO_READS
                          for _ in range(6))
            result = play_hand([REGISTRY['S55']] * 6, [1500] * 6, 20, 900 + hand, trace=True, payouts=pay)
            used = set(result['board']).union(*result['holes'])
            board = result['board'] + [c for c in CARD_TEXT if c not in used][:5 - len(result['board'])]
            for raw in result['observations']:
                o = observation(raw, reads=reads)
                if o.board:
                    continue  # after the flop the two sides sample their equities separately
                for sid, rows in (('T10', learned.choices(o)), ('T11', learned.choices(o, True)), ('T12', learned.action_mix(o))):
                    expected = np.zeros(9)
                    for r in rows:
                        if r['probability'] > 0:
                            k = {'fold': 0, 'call': 1}.get(r['action']) if r['action'] != 'raise' else \
                                next(i for i, amount in F.menu(o).items() if i > 1 and amount == r['raise_to'])
                            expected[k] = r['probability']
                    got = native.mix_at(policy[sid], o, [1500] * 6, result['holes'], board)
                    np.testing.assert_allclose(got, expected, atol=.012, err_msg=sid)
                    seen[sid].append(got.max())
        self.assertGreater(len(seen['T10']), 30)
        self.assertLess(min(seen['T12']), .95)  # some of these spots really are mixed
        self.assertEqual(min(seen['T11']), 1)

    def test_self_play_learns_to_fold_the_worst_hands(self):
        from concurrent.futures import ThreadPoolExecutor
        from pokerlab.valuenet.learner import SIZES, Learner, forward, init
        rng = np.random.default_rng(2)
        learner = Learner(init(SIZES, rng), 120_000, rng, rate=.05, fold=True)
        cfg = native.Config(max_session=1, max_warm=0, explore=.1, hu_share=1., short_share=0., equal_share=1.,
                            tough_share=1., soft_share=0., keep_preflop=1., anonymous=1., fixed_players=2, fixed_depth=10)
        for r in range(6):
            me = native.array([native.learning_policy(native.NativeNet(learner.average, fold=True), heat=.1)])
            learner.collect(ThreadPoolExecutor(2), 2, lambda k, n: native.generate(me[0], me, me, cfg, r * 8 + k, n), 40_000)
            learner.fit(120, 1024, 1e-3)
        self.assertEqual(learner.buffer.count, 120_000)
        # Facing an all-in at 10 big blinds the best hands call and the worst mostly fold. Ten hands each, because
        # rounding differs between processors and a short run may get a single hand wrong.
        o = Observation(('As', 'Ad'), (), 0, 2, 2, 180, 20, 220, 180, 20, None, None, 0., 1, False, False,
                        history=((1, 0, 'allin', 200, 10, 30, 0, 190, 2),), stacks=(180, 0), bets=(20, 200))
        x, hands = learned._every_hand(o, F.CASH)
        q = forward(learner.average, x, hands)[3]
        calls = 1 / (1 + np.exp((q[:, 0] - q[:, 1]) / (.1 * np.exp(-1.5 * x[:, 27]))))
        best, worst = ([class_name(c) in hands for c in range(169)] for hands in (
            {'AA', 'KK', 'QQ', 'JJ', 'TT', '99', 'AKs', 'AKo', 'AQs', 'AQo'},
            {'72o', '82o', '83o', '92o', '62o', '73o', '63o', '42o', '32o', '43o'}))
        self.assertEqual((sum(best), sum(worst)), (10, 10))
        self.assertGreater(calls[best].mean(), .8)
        self.assertLess(calls[worst].mean(), .5)

    def test_close_actions_are_all_played_and_raise_sizes_share_one_part(self):
        """Folding, calling and raising start out equal. Only the small blind may call when everybody has folded."""
        from pokerlab.valuenet.learner import SIZES, init
        w = {k: np.zeros_like(v) for k, v in init(SIZES, np.random.default_rng(1)).items()}
        for seat in (5, 0):
            o = opening(seat)
            pot = np.exp(-1.5 * F.features(o)[0][27])
            holes = [('2c', '3d'), ('4c', '5d'), ('6c', '7d'), ('8c', '9d'), ('Tc', 'Jd'), ('Qc', 'Kd')]
            holes[seat] = o.hole
            for gap, expected in ((0., 1.), (.05, np.exp(-1)), (.5, np.exp(-10))):  # worse than folding, in pots
                w['b4'][1:] = -gap * pot
                policy = native.learning_policy(native.NativeNet(w, fold=True), heat=.05)
                p = native.mix_at(policy, o, [2000] * 6, holes, ['2h', '3h', '4h', '5h', '6h'])
                self.assertAlmostEqual(p.sum(), 1)
                self.assertAlmostEqual(p[1] / p[0], expected if seat == 0 else 0, places=4)
                self.assertAlmostEqual(p[2:].sum() / p[0], expected, places=4)
            self.assertEqual(F.limps_in(o), seat == 5)

    def test_all_labels_of_a_run_are_kept_and_later_rounds_drawn_more_often(self):
        from pokerlab.valuenet.learner import BLOCK, SIZES, Learner, Spots, init
        rng, n, take = np.random.default_rng(8), 1000, 4
        store = Spots(4 * n, take, F.CASH)
        for r in range(4):
            x = np.full((n, F.CASH), r + .5, dtype=np.float16)
            x[:, list(native.READ)], x[:, 224:] = 0, 0  # they are not kept
            x[:, 0], x[:, 185] = np.arange(n) // take, np.arange(n) % take  # the spot and the hand
            mask = np.where(np.arange(n) < n // 2, 0b100111, 0b100011).astype(np.uint16)  # the third bit: the worth is known
            store.add(x, np.arange(n) % 169, mask, np.full((n, 9), r), np.full((n, 9), 9 - r), rng)
        self.assertEqual(store.count, 4 * n // BLOCK)  # what is left of a round goes into the blocks of the next one
        learner = Learner(init(SIZES, rng), store, rng, labels='often', power=1)
        x, cls, legal, y = learner.batch(1024)
        self.assertEqual((len(x), sorted(set(legal.sum(1)))), (1024, [3.]))
        x2, _, legal2, y2 = store.rows(np.arange(store.count), 'worth')
        self.assertAlmostEqual(legal2[:, native.VALUE].mean(), .5, delta=.05)  # only where somebody knows
        np.testing.assert_array_equal(y2[:, native.VALUE], (x2[:, 1] - .5) * legal2[:, native.VALUE])
        np.testing.assert_array_equal(x[:, 1] - .5, 9 - y[:, 0])
        np.testing.assert_array_equal(x[:, 0].reshape(-1, take), x[::take, :1].repeat(take, 1))  # hands of a spot stay together
        np.testing.assert_array_equal(x[:, 185].reshape(-1, take), np.tile(np.arange(take), (256, 1)))
        self.assertGreater(len(set(x[:BLOCK, 0])), 50)  # but neighbouring spots are not from the same few hands
        for power in (1, 3):
            at, share = store.starts(rng, 4000, 4 * BLOCK, power), np.diff(np.linspace(0, 1, 6) ** (power + 1))
            np.testing.assert_allclose(np.histogram(at, 5, (0, store.count))[0] / at.size, share, atol=.02)
        self.assertGreaterEqual(store.starts(rng, 100, BLOCK, recent=1).min(), 3 * n // BLOCK)
        lead = store.starts(rng, 4000, BLOCK, 1, lead=.5, near=.05)
        self.assertGreater((lead == store.count - 1).mean(), .5)

    def test_whole_ranges_agree_with_single_hands(self):
        """What an action is worth on average does not depend on how it is found out."""
        w = network('balanced.npz').w
        nothing = native.NativeNet({k: np.zeros_like(v) for k, v in w.items()}, fold=True)  # a critic that values no spot
        me = native.learning_policy(native.NativeNet(w, fold=True), nothing, heat=.3)
        for players in (2, 4):
            cfg = native.Config(max_session=1, max_warm=0, explore=0., hu_share=1., short_share=0., equal_share=1., tough_share=1.,
                                soft_share=0., keep_preflop=.3, anonymous=1., cut=1., odd=0., fixed_players=players, fixed_depth=60)
            x, cls, mask, y, about = native.ranges(me, cfg, 3, 160_000, 16)
            z = about[:, 2 + native.VALUE].copy()
            about[:, 2 + native.VALUE] = 0
            np.testing.assert_allclose(z, (about[:, 2:] * y).sum(1), atol=1e-3)  # a spot is worth what the mix of actions is
            y = np.where(mask[:, None] >> np.arange(9) & 1, y - z[:, None], np.nan)
            one = native.array([me])
            x2, _, mask2, y2, about2 = native.generate(me, one, one, cfg, 4, 400_000)
            y2 = np.where(mask2[:, None] >> np.arange(9) & 1, y2, np.nan)
            y2[:, native.VALUE], y[:, native.VALUE] = np.nan, np.nan
            for s in range(4):
                here, there = about[:, 1] == s, about2[:, 1] == s
                np.testing.assert_allclose(about[here, 2:].mean(0), about2[there, 2:].mean(0), atol=.02)
                for a in (1, 3, 5, 7, 8):
                    first, second = (v[~np.isnan(v)] for v in (y[here, a], y2[there, a]))
                    if min(len(first), len(second)) > 4000:
                        # 16 hands share their luck
                        error = (first.std() ** 2 / len(first) * 16 + second.std() ** 2 / len(second)) ** .5
                        self.assertLess(abs(first.mean() - second.mean()), 4 * error + .01, (players, s, a))

    def test_self_play_goes_on_where_it_was_stopped(self):
        from pokerlab.valuenet import selfplay
        names = ('balanced.npz', 'balanced_advantages.npz', 'balanced_critic.npz')

        def run(folder, stop=0):
            count, real = [], selfplay.cosine

            def cosine(*args):
                count.append(1)
                if len(count) == stop:
                    raise KeyboardInterrupt
                return real(*args)
            argv = ('selfplay --rounds 60 --states 1024 --players 2 --depth 20 --check 1000 --batch 256 --recent 4000 --polish 20 '
                    f'--know 0 --folder {folder}/state --out {folder}/balanced.npz').split()
            with mock.patch('sys.argv', argv), mock.patch.object(selfplay, 'cosine', cosine), \
                    mock.patch.object(selfplay, 'score', lambda *a: {}), \
                    mock.patch.object(native, 'strength_tables', lambda *a: None), contextlib.redirect_stdout(io.StringIO()):
                selfplay.main()
        with tempfile.TemporaryDirectory() as once, tempfile.TemporaryDirectory() as twice:
            run(once)
            with self.assertRaises(KeyboardInterrupt):
                run(twice, stop=56)  # it remembers every fiftieth round
            self.assertTrue(Path(twice, 'state', 'state.npz').exists())
            run(twice)
            self.assertFalse(Path(twice, 'state').exists())
            for name in names:
                with np.load(f'{once}/{name}') as a, np.load(f'{twice}/{name}') as b:
                    for k in set(a.files) - {'meta'}:
                        np.testing.assert_allclose(a[k], b[k], atol=1e-3, err_msg=name)
            first = network('balanced.npz').w['w1'].shape
            with np.load(f'{once}/balanced.npz') as a:
                self.assertEqual(a['w1'].shape[-2:], first[-2:])

    def test_strength_tables_agree_with_sampling(self):
        """Two flops and turns that differ only in the names of the suits share a row, which fits what sampling finds."""
        lib, rng = native.lib(), random.Random(12)
        for street, boards, rows, runouts in ((3, 22_100, 1755, 60), (4, 270_725, 16_432, 0)):
            ids, turns = np.zeros(boards, dtype=np.uint16), np.zeros(boards, dtype=np.uint8)
            cards = np.zeros((rows, street), dtype=np.uint8)
            self.assertEqual(lib.api_boards(street, native._ptr(ids), native._ptr(turns), native._ptr(cards)), rows)
            self.assertEqual(len(np.unique(ids)), rows)
            row = rng.randrange(rows)
            out = np.zeros((1, 1326, 5), dtype=np.uint16)
            lib.api_strengths(street, native._ptr(cards), native.C.c_long(row), native.C.c_long(row + 1), runouts,
                              native.C.c_uint64(5), native._ptr(out))
            board, gaps, k = tuple(CARD_TEXT[c] for c in cards[row]), [], 0
            for a in range(52):
                for b in range(a + 1, 52):
                    if a not in cards[row] and b not in cards[row] and rng.random() < .05:
                        gaps.append(out[0, k] / 65535 - np.array(F.strength((CARD_TEXT[a], CARD_TEXT[b]), board)))
                    k += 1
            gaps = np.abs(gaps)
            self.assertLess(gaps[:, :2].max(), 1e-4)
            self.assertLess(gaps[:, 2:].mean(), .03 if street == 3 else .01)

    def test_players_mix_the_same_when_many_hands_are_looked_at_together(self):
        """What ranges.c notes about T10 and T12 is what the networks say in Python."""
        values, balanced = network('weights.npz'), network('balanced.npz')
        mix = native.NativeNet(balanced.w, fold=True)
        critic = native.NativeNet({k: np.zeros_like(v) for k, v in balanced.w.items()}, fold=True)
        cfg = native.Config(max_session=1, max_warm=0, explore=0., hu_share=.3, short_share=.5, equal_share=1., tough_share=1.,
                            soft_share=0., keep_preflop=.5, anonymous=1., cut=1., odd=.2)
        t10 = native.net_policy(native.NativeNet(values.w), base=mix, critic=critic, margins=MARGINS[1:] * 2)
        for name, player in (('T12', native.average_policy(mix, critic=critic)), ('T10', t10)):
            x, cls, mask, _, about = native.ranges(player, cfg, 5, 8000, 4)
            x, often = x.astype(np.float32), about[:, 2:].copy()
            first = (x[:, 0] > 0) & (x[:, 30] > 0) & ~((x[:, 47] > 0) | (x[:, 4] > 0) | (x[:, 18] > 0) | (x[:, 19] > 0))
            deep, expected = np.expm1(3 * x[:, 27]) > DEEP * 1.001, np.zeros((len(x), 9))
            legal = mask[:, None] >> np.arange(9) & 1 > 0
            legal[first, 1], legal[deep, 8] = False, False
            for kind in np.unique(legal, axis=0):
                rows = (legal == kind).all(1)
                expected[rows] = balanced.mix(x[rows], cls[rows], np.flatnonzero(kind))
                if name == 'T10':
                    q = np.where(kind, values.values(x[rows], cls[rows]), -1e9)
                    expected[rows] = near_best(q, expected[rows], np.exp(-1.5 * x[rows, 27:28]), 1.)
            often[:, native.VALUE], expected[:, native.VALUE] = 0, 0  # the worth of the spot is noted there
            gap = np.abs(often - expected).max(1)
            self.assertGreater(len(gap), 7000)
            self.assertLess(np.quantile(gap, .98), .05, name)  # rounding may tip an action over the edge of what is dropped

    def test_fitting_whole_spots_in_c_agrees_with_numpy(self):
        from pokerlab.valuenet import learner as train
        if not native.fitter():
            self.skipTest('no matrix unit')
        rng, n = np.random.default_rng(4), 8192
        for take, width in ((1, F.DENSE), (8, F.CASH), (16, F.CASH)):
            x = (rng.random((n, width)) * (rng.random((n, width)) < .4)).astype(np.float16)
            x[:, list(native.READ)], x[:, 224:226] = 0, 0
            mask = (rng.integers(0, 512, n) & 0b110101100 | 0b11).astype(np.uint16)
            store = train.Spots(n, take, width)
            share = np.arange(n) // take * take  # hands of a spot share the public inputs and the actions
            x[:, :native.OWN], x[:, 224:], mask = x[share][:, :native.OWN], x[share][:, 224:], mask[share]
            often = rng.random((n, 9)) * (mask[:, None] >> np.arange(9) & 1) * np.isin(np.arange(9), MIXED)
            store.add(x, rng.integers(0, 169, n).astype(np.uint8), mask, rng.normal(size=(n, 9)),
                      often / often.sum(1, keepdims=True), rng)
            for what in ('y', 'often', 'worth'):
                start, moved = train.init(train.SIZES, rng, width), []
                for fast in (True, False):
                    one = train.Learner(start, store, np.random.default_rng(1), labels=what, power=1)
                    if fast:
                        one.fit(30, 1024, 1e-3)
                    else:
                        for _ in range(30):
                            one.step(1024, 1e-3)
                    moved.append(one.average)
                gap, way = (np.concatenate([(a[k] - b[k]).ravel() for k in train.KEYS])
                            for a, b in ((moved[0], moved[1]), (moved[1], start)))
                self.assertLess(np.linalg.norm(gap), .2 * np.linalg.norm(way), (take, what))

    def test_each_kind_of_spot_has_its_network(self):
        """Python and C pick the same one of the eight."""
        from pokerlab.valuenet.learner import PARTS, SIZES, init
        from pokerlab.valuenet.net import Network, part_of
        rng = np.random.default_rng(6)
        w = init(SIZES, rng, F.CASH, parts=PARTS)
        net, twin = Network(w, learned_fold=True), native.NativeNet(w, fold=True)
        x = np.zeros((40, native.DENSE), dtype=np.float32)
        x[:, 9:F.CASH] = rng.random((40, F.CASH - 9))
        x[np.arange(40), np.arange(40) % 4] = 1  # the street
        x[np.arange(40), 4 + np.arange(40) // 4 % 2 * 3] = 1  # two or five players
        self.assertEqual(part_of(x, PARTS).tolist(), list(range(8)) * 5)
        cls, q = rng.integers(0, 169, 40), np.zeros((40, native.NACT), dtype=np.float32)
        for k in range(40):
            native.lib().api_forward(native.C.byref(twin.struct), native._ptr(x[k]), int(cls[k]), native._ptr(q[k]))
        np.testing.assert_allclose(q, net.values(x[:, :F.CASH], cls), atol=1e-4)
        np.testing.assert_allclose(q[7], net.values(x[7, :F.CASH], cls[7]), atol=1e-4)
        streets = [np.concatenate([np.roll(x[0, :4], k), x[0, 4:F.CASH]]) for k in range(4)]
        self.assertGreater(np.ptp([net.values(row, 5)[3] for row in streets]), 1e-3)

    def test_fitting_in_c_agrees_with_numpy(self):
        from pokerlab.valuenet import learner as train
        if not native.fitter():
            self.skipTest('no matrix unit')
        rng = np.random.default_rng(4)
        x = (rng.random((8192, F.CASH)) * (rng.random((8192, F.CASH)) < .4)).astype(np.float16)
        cls, mask = rng.integers(0, 169, 8192).astype(np.uint8), rng.integers(2, 512, 8192).astype(np.uint16) | 2
        y = rng.random((8192, 9))
        start, results = train.init(train.SIZES, rng), []
        for fast in (True, False):
            one = train.Learner({k: v.copy() for k, v in start.items()}, 8192, np.random.default_rng(1), fold=True)
            one.store(x, cls, mask, y.astype(np.float32))
            if not fast:
                one.fit = lambda *a: float(np.mean([one.step(*a[1:]) for _ in range(a[0])]))
            results.append((one.fit(30, 1024, 1e-3), one.average))
        self.assertAlmostEqual(results[0][0] / results[1][0], 1, places=2)
        for k in train.KEYS:
            moved = np.linalg.norm(results[1][1][k] - start[k])
            self.assertLess(np.linalg.norm(results[0][1][k] - results[1][1][k]), .2 * moved, k)

    def test_a_critic_sees_only_what_hands_really_brought_in(self):
        mix = native.NativeNet(network('balanced.npz').w, fold=True)
        player = native.average_policy(mix)
        field = native.array([player])
        cfg = native.Config(max_session=1, max_warm=0, explore=0., hu_share=1., short_share=0., equal_share=1.,
                            tough_share=1., soft_share=0., keep_preflop=1., anonymous=1., fixed_players=2, fixed_depth=50)
        x, _, mask, y, info = native.generate(player, field, field, cfg, 3, 30_000)
        self.assertEqual(set(mask[:-20].tolist()), {1 << 2})
        self.assertFalse(y[:, [0, 1, 3, 4, 5, 6, 7, 8]].any())
        first = np.abs(x[:, 22] - np.log1p(1.5) / 5) < .001  # the small blind before anyone has acted
        back = (y[:, 2] * info[:, 0])[first & (mask > 0)]
        self.assertGreater(len(back), 3000)
        self.assertLessEqual(np.abs(back).max(), 50.5 + 1e-3)
        self.assertTrue(-.5 < back.mean() < 1.5, back.mean())  # playing on is worth about as much as folding or more
        # A critic that calls every later spot worthless: a limp then loses exactly the half blind it costs.
        nothing = native.NativeNet({k: np.zeros_like(v) for k, v in network('balanced.npz').w.items()}, fold=True)
        cfg.cut = 1.
        hero = native.net_policy(native.NativeNet(network('weights.npz').w), critic=nothing)
        x, _, _, y, info = native.generate(hero, field, field, cfg, 4, 4000)
        first = np.abs(x[:, 22] - np.log1p(1.5) / 5) < .001
        np.testing.assert_allclose((y[:, 1] * info[:, 0])[first], -.5, atol=1e-5)

    def test_random_actions_do_not_favour_hands_that_end_soon(self):
        """A critic learns the same about a first decision whether or not later ones may be random."""
        player, seen = native.average_policy(native.NativeNet(network('balanced.npz').w, fold=True)), []
        field = native.array([player])
        for explore in (0., .6):
            cfg = native.Config(max_session=1, max_warm=0, explore=explore, hu_share=1., short_share=0., equal_share=1.,
                                tough_share=1., soft_share=0., keep_preflop=1., anonymous=1., fixed_players=2, fixed_depth=50)
            x, _, mask, y, info = native.generate(player, field, field, cfg, 6, 250_000)
            first = (mask > 0) & (np.abs(x[:, 22] - np.log1p(1.5) / 5) < .001)
            won = y[first, native.VALUE] * info[first, 0]
            seen.append((won.mean(), won.std() / len(won) ** .5))
        (a, da), (b, db) = seen
        self.assertLess(da, .08)
        self.assertLess(abs(a - b), 4 * (da ** 2 + db ** 2) ** .5, seen)

    def test_a_network_learns_an_action_mix(self):
        from pokerlab.valuenet.learner import SIZES, Learner, init
        rng = np.random.default_rng(3)
        learner = Learner(init(SIZES, rng), 20_000, rng, rate=.05, fold=True, labels='often')
        x = rng.random((20_000, F.CASH)).astype(np.float16)
        y = np.zeros((20_000, 9), dtype=np.float32)
        y[:, 0], y[:, 1], y[:, 5] = .2, .3 + .4 * (x[:, 0] > .5), .5 - .4 * (x[:, 0] > .5)
        learner.store(x, np.zeros(20_000, dtype=np.uint8), np.full(20_000, 0b100011, dtype=np.uint16), y)
        learner.fit(300, 1024, 1e-3)
        from pokerlab.valuenet.net import Network
        p = Network(learner.average, learned_fold=True).mix(x[:2000].astype(np.float32), np.zeros(2000, dtype=int), (0, 1, 5))
        self.assertLess(np.abs(p - y[:2000]).mean(), .03)

    def test_several_players_become_one_who_follows_each_of_them_equally_often(self):
        from concurrent.futures import ThreadPoolExecutor
        from pokerlab.valuenet.learner import PARTS, init
        from pokerlab.valuenet.net import Network
        from pokerlab.valuenet.selfplay import together
        rng, players = np.random.default_rng(1), []
        for calls in (.2, .8):  # both never fold and raise otherwise, always by the pot
            w = init((32, 32, 32), rng, parts=PARTS)
            w['w4'][:], w['b4'][:] = 0, -20
            w['b4'][:, 1], w['b4'][:, 5] = np.log(calls), np.log(1 - calls)
            players.append(w)
        who = Network(together(players, rng, ThreadPoolExecutor(2), rounds=4, states=8192, steps=600), learned_fold=True)
        cfg = native.Config(max_session=1, max_warm=0, explore=0., hu_share=1., short_share=0., equal_share=1., tough_share=1.,
                            soft_share=0., keep_preflop=1., anonymous=1., cut=1., odd=0., fixed_players=2, fixed_depth=200)
        critic = native.NativeNet({k: np.zeros_like(v) for k, v in players[0].items()}, fold=True)
        first = native.average_policy(native.NativeNet(players[0], fold=True), critic=critic)
        x, cls, mask, _, _ = native.ranges(first, cfg, 2, 8192, 1)
        raises, calls = x[:, 38] * 2 + x[:, 40] * 2, x[:, 39] * 2 + x[:, 41] * 2  # his own earlier actions in the hand
        seen = {}
        for r, c in ((0, 0), (0, 1), (1, 0)):
            rows = (raises == r) & (calls == c) & (mask >> 5 & 1 == 1) & (x[:, :4].argmax(1) == (r + c > 0))
            self.assertGreater(rows.sum(), 50)
            seen[r, c] = who.mix(x[rows].astype(np.float32), cls[rows], (0, 1, 5))[:, 1].mean()
        self.assertAlmostEqual(seen[0, 0], .5, delta=.1)
        self.assertGreater(seen[0, 1], seen[1, 0] + .15)  # who called before is more likely to be the one who calls

    def test_records_can_be_added_to_hands_that_were_played_among_strangers(self):
        from pokerlab.valuenet.train import acquaint
        record, rows, expected = (80, 30, 20, 4, 40, 9, 15, 20, 40, 30, 20, 25, 22, 9), [], []
        for hand in range(40):
            n = 2 + hand % 5
            for raw in play_hand([REGISTRY['S55']] * n, [1500] * n, 20, 500 + hand, trace=True)['observations']:
                o = observation(raw)
                rows.append(F.features(observation(raw, reads=()))[0][:F.CASH])
                expected.append(F.features(observation(raw, reads=(record,) * o.players))[0][:F.CASH])
        x, known = np.array(rows, dtype=np.float16), np.array([F.read_features(record)], dtype=np.float16)
        self.assertGreater(len(x), 100)
        np.testing.assert_allclose(acquaint(x, [known] * 5, np.random.default_rng(1)), expected, atol=2e-3)
        self.assertGreater(np.abs(x - np.array(expected)).max(), .1)

    def test_a_trainee_learns_to_beat_a_player_who_acts_at_random(self):
        from pokerlab.valuenet.respond import respond_whole
        even = native.NativeNet({k: np.zeros_like(v) for k, v in network('balanced.npz').w.items()}, fold=True)
        with mock.patch.object(native, 'strength_tables', lambda *a: None):  # they take minutes to compute
            won, error = respond_whole(native.average_policy(even), 20, rounds=12, states=2048, deals=4000)
        self.assertGreater(won, 50 + error)

    def test_one_round_of_training_already_beats_its_teacher(self):
        from concurrent.futures import ThreadPoolExecutor
        from pokerlab.valuenet import learner as train
        rng = np.random.default_rng(1)
        s55 = native.policy(REGISTRY['S55'])
        pool = native.array([s55])
        cfg = native.Config(max_session=1, max_warm=0, explore=.12, hu_share=1., short_share=0., equal_share=1.,
                            tough_share=0., soft_share=0., keep_preflop=.6, anonymous=1., fixed_players=2, fixed_depth=100)
        learner = train.Learner(train.init(train.SIZES, rng), 60_000, rng, rate=.02)
        learner.collect(ThreadPoolExecutor(2), 2, lambda k, n: native.generate(s55, pool, None, cfg, 5 + k, n), 60_000)
        self.assertEqual(learner.buffer.count, 60_000)
        rows = learner.batch(20_000)
        before = train.gradients(learner.average, *rows)[0]
        learner.fit(220, 2048, 1e-3)
        self.assertLess(train.gradients(learner.average, *rows)[0], .97 * before)
        trained = native.net_policy(native.NativeNet(learner.average), soft=True)
        self.assertGreater(native.match(trained, [s55], 2, 100, 20_000, 77).mean(), 0)
        with tempfile.TemporaryDirectory() as folder:
            w = learner.average
            train.save(folder + '/w.npz', w, {'states': 1})
            again, meta = train.load(folder + '/w.npz')
            self.assertEqual(meta, {'states': 1})
            self.assertTrue(all(np.allclose(again[k], w[k], atol=2e-3) for k in w))


if __name__ == '__main__':
    unittest.main()
