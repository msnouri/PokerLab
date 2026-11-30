"""Equation, scale, equilibrium, held-out evaluation and artifact checks."""
from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np

from pokerlab.agent import Agent
from pokerlab.engine import play_hand
from pokerlab.research.iro_prm import IRORegretMatcher, equal_norm_shift
from pokerlab.research.last_iterate import audit, deal_units, freeze, statistical_summary, train_model
from pokerlab.research.policy import blueprints
from pokerlab.research.solver import BucketGame, Solver
from pokerlab.strategies import all_strategies


class LearnerTests(unittest.TestCase):
    def test_shift_against_independent_bisection_and_norm(self):
        rng = np.random.default_rng(891)
        q = rng.uniform(.01, 3, (80, 6))
        m = rng.normal(0, 4, q.shape)
        result = equal_norm_shift(q, m)
        for i in range(len(q)):
            radius = np.linalg.norm(q[i])
            a = q[i] + m[i]
            lo, hi = a.max() - radius, a.max()
            for _ in range(70):
                mid = (lo + hi) / 2
                if np.linalg.norm(np.maximum(a - mid, 0)) > radius:
                    lo = mid
                else:
                    hi = mid
            np.testing.assert_allclose(result[i], a - (lo + hi) / 2, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(np.maximum(result, 0), axis=1), np.linalg.norm(q, axis=1))

    def test_unclipped_negative_coordinates_enter_accumulation(self):
        # Paper's two-action example: q=(1/4,0), prediction=(1/2,0).
        # v=(1/4,-1/2), play=(1,0). New u=(-1,1) gives correction=(0,5/2).
        # Clipping v before accumulation incorrectly gives q_2=5/2 instead of 2.
        learner = IRORegretMatcher(np.array([[.25, 0.]]))
        learner.previous_utility[:] = [.5, 0.]
        np.testing.assert_array_equal(learner.play(), [[1., 0.]])
        np.testing.assert_allclose(learner.unclipped, [[.25, -.5]])
        learner.observe([[-1., 1.]])
        np.testing.assert_allclose(learner.regret, [[.25, 2.]])

    def test_zero_regret_ignores_even_a_nonzero_prediction(self):
        learner = IRORegretMatcher(np.zeros((1, 3)))
        learner.previous_utility[:] = [50., -20., 4.]
        np.testing.assert_allclose(learner.play(), [[1/3]*3])
        learner.observe([[1., 2., 3.]])
        np.testing.assert_allclose(learner.regret, [[0., 0., 1.]])

    def test_scale_invariance_and_matrix_equilibrium(self):
        # Independently known equilibrium x=y=(2/5,3/5), game value 1/5.
        matrix = np.array([[2., -1.], [-1., 1.]])
        profiles = []
        for scale in (1e-8, 1., 1e8):
            row = IRORegretMatcher(np.zeros((1, 2)))
            column = IRORegretMatcher(np.zeros((1, 2)))
            x, y = row.played[0], column.played[0]
            for _ in range(250):
                x = row.play()[0]
                column.observe((-scale * matrix.T @ x)[None, :])
                y = column.play()[0]
                row.observe((scale * matrix @ y)[None, :])
            np.testing.assert_allclose(x, [.4, .6], atol=1e-8)
            np.testing.assert_allclose(y, [.4, .6], atol=1e-8)
            self.assertAlmostEqual(float(x @ matrix @ y), .2, places=12)
            profiles.append((x, y))
        for pair in profiles:
            np.testing.assert_allclose(pair, profiles[1], atol=1e-12)

    def test_invalid_input_does_not_silently_make_a_policy(self):
        for q, m in (([[-1., 1.]], [[0., 0.]]), ([[1., 0.]], [[np.nan, 0.]])):
            with self.assertRaises(ValueError):
                equal_norm_shift(q, m)


class SolverExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = Solver(BucketGame.kuhn(), 'iro_prm_plus').train(1000)

    def test_kuhn_known_value_for_latest_and_average(self):
        latest = self.solver.evaluate(self.solver.policy)
        self.assertAlmostEqual(latest['value_p0'], -1/18, places=10)
        self.assertLess(latest['nash_conv'], 1e-8)
        self.assertLess(self.solver.evaluate()['nash_conv'], .002)

    def test_frozen_views_are_independent_snapshots(self):
        frozen = freeze(self.solver, self.solver.policy)
        before = json.dumps(frozen, sort_keys=True)
        self.solver.step()
        self.assertEqual(before, json.dumps(frozen, sort_keys=True))
        self.assertFalse(np.shares_memory(self.solver.policy[id(self.solver.game.root)],
                                         self.solver.averaged()[id(self.solver.game.root)]))

    def test_explicit_experiment_model_preserves_shipped_model_and_legality(self):
        production = blueprints()
        before = json.dumps(production, sort_keys=True)
        model = train_model(('iro_prm_plus',), .01, buckets=3, sprs=(1.,))
        baseline = next(s for s in all_strategies() if s.id == 'S55')
        candidate = replace(baseline, research='iro_prm_plus_latest', id='offline_test')
        with self.assertRaises(ValueError):
            Agent(candidate)  # Not silently installed in the production registry.
        modes = set()
        for seed in range(40):
            result = play_hand([candidate, baseline], [2000, 2000], 20, 981000+seed,
                               trace=True, blueprint_data=model)
            self.assertEqual(sum(result['net']), 0)
            for observation in result['observations']:
                self.assertNotIn('holes', observation)
                self.assertNotIn('deck', observation)
            modes.update(result['seat_modes'][0])
        self.assertIn('research_blueprint', modes)
        self.assertIn('fallback_preflop', modes)
        self.assertEqual(before, json.dumps(blueprints(), sort_keys=True))

    def test_intervals_and_paired_differences_use_deals_not_seat_rows(self):
        candidates = {'iro_prm_plus_average': {'algorithm': 'iro_prm_plus', 'view': 'average'},
                      'iro_prm_plus_latest': {'algorithm': 'iro_prm_plus', 'view': 'latest'}}
        rows = []
        for candidate, shift in zip(candidates, (0., 1.)):
            for deal, value in enumerate((1., 2., 3.)):
                for seat in (0, 1):
                    rows.append((candidate, deal, seat, 20+deal*1009, value+shift))
        units = deal_units(rows, candidates, 3, 20)
        np.testing.assert_array_equal(units['iro_prm_plus_average'], [100., 200., 300.])
        result = statistical_summary(rows, {'candidates': candidates}, 3, 20)
        self.assertEqual(result['matchups'][0]['independent_deals'], 3)
        self.assertAlmostEqual(result['matchups'][0]['bb100'], 200.)
        # t_(.975,2)=4.3026527297; sample sd=100 and n=3.
        self.assertAlmostEqual(result['matchups'][0]['ci95_high'], 448.41377117, places=6)
        self.assertEqual(result['latest_minus_average'][0]['bb100'], 100.)
        for bad in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                deal_units(bad, candidates, 3, 20)

    def test_saved_experiment_is_auditable(self):
        directory = Path(__file__).resolve().parents[1] / 'research_results/iro_prm_2026_11'
        self.assertTrue(audit(directory)['passed'])


if __name__ == '__main__':
    unittest.main()
