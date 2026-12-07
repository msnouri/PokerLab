"""Information boundaries, probability math, finite-game certificates and lifecycle."""
from pathlib import Path
import unittest

import numpy as np

from pokerlab.agent import Agent, Observation
from pokerlab.engine import play_hand
from pokerlab.strategies import selectable_strategies
from pokerlab.research.slme import fit_mixture
from pokerlab.research.style_ranges import library, profile, public_observation
from pokerlab.research.predictive_do import (NumpyActor, actor_input, candidates,
                                            equilibrium, kuhn_matrix, run, state)
from pokerlab.research.opponent_population_benchmark import audit, block, units


def spot(**changes):
    values = dict(hole=('As','Kd'), board=(), seat=0, players=2, active=2, stack=1990,
                  big_blind=20, pot=30, to_call=10, bet=10, min_raise_to=40,
                  max_raise_to=2000, position=0., street_raises=0,
                  preflop_raiser=False, checked_before=False)
    values.update(changes)
    return Observation(**values)


def agent(sid):
    return Agent(next(s for s in selectable_strategies() if s.id == sid))


class SLMETests(unittest.TestCase):
    def test_analytic_mle_monotonicity_and_log_offset(self):
        q = np.log(np.r_[np.tile([[.9,.1]],(700,1)),np.tile([[.1,.9]],(300,1))])
        fitted = fit_mixture(q)
        np.testing.assert_allclose(fitted['weights'], [.75,.25], atol=1e-7)
        self.assertGreaterEqual(np.diff(fitted['objective']).min(), -1e-12)
        np.testing.assert_allclose(fit_mixture(q+np.arange(len(q))[:,None]*100)['weights'], fitted['weights'], atol=1e-10)

    def test_impossible_data_rejected_and_empty_data_uniform(self):
        for q in ([[float('-inf'),float('-inf')]], [[float('nan'),0]], [[float('inf'),0]], []):
            with self.assertRaises(ValueError):
                fit_mixture(q)
        np.testing.assert_array_equal(fit_mixture(np.empty((0,2)))['weights'], [.5,.5])

    def test_marginalization_matches_explicit_sum_and_blocks_cards(self):
        model = library()
        record = (1,0,'raise',60,10,30,0,1990,2)
        obs = dict(history=(record,), board=(), known=('As','Kd'), opponent=1)
        joint = model.joint(**obs)
        np.testing.assert_allclose(model.log_likelihood(obs), np.log(np.exp(joint).sum(axis=1)), atol=1e-12)
        weights = np.array(profile()['weights'])
        expected = np.exp(joint)*weights[:,None]
        expected /= expected.sum()
        cards, styles = model.posterior(obs, weights)
        np.testing.assert_allclose(cards, expected.sum(axis=0), atol=1e-14)
        np.testing.assert_allclose(styles, expected.sum(axis=1), atol=1e-14)
        from pokerlab.ranges import dead_mask
        self.assertEqual(cards[dead_mask(obs['known'])].sum(),0.)
        with self.assertRaises(ValueError):
            model.log_likelihood({**obs,'opponent_hole':('Ac','Ad')})

    def test_public_extraction_does_not_read_opponent_cards(self):
        a = dict(holes=[('As','Kd'),('Ac','Ad')], history=[], board=[])
        b = {**a, 'holes':[('As','Kd'),('2s','3s')]}
        self.assertEqual(public_observation(a,0,1), public_observation(b,0,1))


class FiniteGameTests(unittest.TestCase):
    def test_independent_kuhn_value(self):
        a = kuhn_matrix()
        x,y = equilibrium(a)
        self.assertAlmostEqual(float(x@a@y), -1/18, places=11)
        self.assertLess((a@y).max()-(x@a).min(), 1e-10)

    def test_admissions_progress_and_full_matrix_gap(self):
        a = np.array([[0.,-1.,1.],[1.,0.,-1.],[-1.,1.,0.]])
        actor = NumpyActor.load(Path(__file__).resolve().parents[1]/'pokerlab/research/pdo_weights.npz')
        for kwargs in ({}, {'actor':actor}, {'random_admission':True}):
            out = run(a,**kwargs)
            self.assertLess(out['gap'],1e-8)
            self.assertLessEqual(out['admissions'],4)
            for first,second in zip(out['trace'],out['trace'][1:]):
                self.assertGreater(len(second['rows'])+len(second['columns']),len(first['rows'])+len(first['columns']))

    def test_actor_sees_rank_graph_not_payoff_values(self):
        a = np.array([[.1,.8,-.2],[.7,-.3,.4],[-.9,.2,.5]])
        s = state(a,[0],[0])
        obs = actor_input(s,candidates(s,np.random.default_rng(3)))
        self.assertEqual(obs['features'].shape[1],6)
        self.assertTrue(set(np.unique(obs['adjacency'])) <= {0.,1.})
        self.assertNotIn('matrix',obs)
        self.assertNotIn('context',obs)
        # Global positive scaling preserves ranks, masses and node features.
        scaled = state(a*2,[0],[0])
        other = actor_input(scaled,candidates(scaled,np.random.default_rng(3)))
        np.testing.assert_array_equal(obs['features'],other['features'])
        np.testing.assert_array_equal(obs['adjacency'],other['adjacency'])


class PolicyTests(unittest.TestCase):
    def test_hand_member_persistence_reset_and_boundary_fallback(self):
        a = agent('T09')
        a.decide(spot(),.15)
        self.assertEqual(a.last_details['policy_path'],'fallback_unknown_hand_boundary')
        a.start_hand()
        a.decide(spot(),.15)
        first = a.research_policy.member
        a.decide(spot(),.95)
        self.assertIs(a.research_policy.member,first)
        a.decide(spot(hand_id='public-session-hand-2'),.95)
        self.assertIsNot(a.research_policy.member,first)
        a.start_hand()
        self.assertIsNone(a.research_policy.member)

    def test_scope_and_legal_full_hands(self):
        for sid in ('T08','T09'):
            a = agent(sid)
            a.decide(spot(players=6),.5)
            self.assertEqual(a.last_details['policy_path'],'fallback_outside_heads_up_cash')
            a.decide(spot(tournament=True),.5)
            self.assertEqual(a.last_details['policy_path'],'fallback_outside_heads_up_cash')
            for seed in range(80,100):
                result = play_hand([a.strategy,agent('S55').strategy],[2000,2000],20,seed,trace=True)
                self.assertEqual(sum(result['net']),0)
                self.assertTrue(all(o['hand_id']=='' for o in result['observations']))

    def test_t08_does_use_inferred_equity_after_an_opponent_action(self):
        a = agent('T08')
        a.decide(spot(history=((1,0,'raise',60,10,30,0,1990,2),)),.5)
        self.assertEqual(a.last_details['policy_path'],'slme_range_equity')
        self.assertTrue(0 <= a.last_details['range_equity'] <= 1)

    def test_invalid_override_rejected(self):
        for value in (-.1,1.1,float('nan')):
            with self.assertRaises(ValueError):
                agent('S55').decide(spot(),equity_override=value)


class EvidenceTests(unittest.TestCase):
    def test_raw_audit(self):
        self.assertTrue(audit()['passed'])

    def test_duplicate_deal_units_and_reproducible_replay(self):
        from pokerlab.research.opponent_population_benchmark import read_rows, OUTPUT
        records = read_rows(OUTPUT/'hands.csv.gz')
        replay,_,_ = block(('novel_style','T08',0,3))
        self.assertEqual(sorted(replay),[r for r in records if r[0]=='novel_style' and r[1]=='T08' and r[2]<3])
        with self.assertRaises(ValueError):
            units(records+[records[0]],2000)


if __name__ == '__main__':
    unittest.main()
