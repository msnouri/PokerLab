"""Optional CPU training checks; enforced in the research-training CI job."""
import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional training dependency torch')
class TorchTrainingTests(unittest.TestCase):
    def test_exported_actor_matches_torch_both_conditional_heads(self):
        import torch
        from pokerlab.research.predictive_train import Networks, weights_of
        from pokerlab.research.predictive_do import NumpyActor, actor_input, candidates, state
        torch.manual_seed(121)
        net = Networks()
        exported = NumpyActor(weights_of(net))
        rng = np.random.default_rng(122)
        for shape in ((7,8),(1,5),(5,1)):
            a = rng.uniform(-1,1,shape)
            s = state(a,[0],[0])
            obs = actor_input(s,candidates(s,rng))
            for choice in (None,*range(len(obs['row_nodes'])+1)):
                # A pass when no column candidate exists is never chosen.
                if choice == len(obs['row_nodes']) and not obs['candidate_columns']:
                    continue
                logits = exported.scores(obs,choice)
                expected = net.actor.distribution(obs,choice).probs.detach().numpy()
                exp = np.exp(logits-np.max(logits)); actual = exp/exp.sum()
                np.testing.assert_allclose(actual,expected,atol=2e-7)
                if choice == len(obs['row_nodes']):
                    self.assertEqual(actual[-1],0.)

    def test_ppo_really_updates_actor_and_critic(self):
        import torch
        from pokerlab.research.predictive_train import Networks, weights_of, train
        torch.manual_seed(123)
        initial = weights_of(Networks())
        weights,meta = train(updates=2,episodes=2,seed=123,validation_games=2)
        for prefix in ('actor.','critic.'):
            self.assertTrue(any(not np.array_equal(v,initial[k]) for k,v in weights.items() if k.startswith(prefix)))
        self.assertTrue(all(np.isfinite(v).all() for v in weights.values()))
        self.assertEqual(meta['updates'],2)


if __name__ == '__main__':
    unittest.main()
