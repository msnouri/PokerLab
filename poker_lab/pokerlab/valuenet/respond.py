"""How much does a player trained only to beat one policy win from it?

For a given policy a fresh network learns from scratch, heads-up at one stack
depth, with that policy as its only opponent. What it then wins on new deals
is a lower bound on how exploitable the policy is there: longer training or a
better learner could win more. An equilibrium strategy would lose nothing on
average whatever the trainee does. evaluate.py runs this for S55 and T10 to T12.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..strategies import selectable_strategies
from . import native
from .learner import SIZES, Learner, cosine, init


def respond(policy, depth=100, rounds=16, states=100_000, seed=1, workers=2, deals=200_000):
    """Train against `policy` alone; returns what the trainee wins in big blinds per 100 hands and its 95 % interval."""
    rng = np.random.default_rng(seed)
    learner, threads = Learner(init(SIZES, rng), 2_000_000, rng, .004), ThreadPoolExecutor(workers)
    pool = native.array([policy])
    s55 = native.policy({s.id: s for s in selectable_strategies()}['S55'])
    for r in range(rounds):
        hero = native.net_policy(native.NativeNet(learner.average), soft=True) if r else s55
        count = states * (1 if r else 3)
        cfg = native.Config(max_session=1, max_warm=0, explore=.12, hu_share=1., short_share=0., equal_share=1.,
                            tough_share=0., soft_share=0., keep_preflop=.6, anonymous=1., cut=0., odd=0.,
                            fixed_players=2, fixed_depth=depth)
        learner.collect(threads, workers, lambda k, n: native.generate(
            hero, pool, None, cfg, seed * 7_000_003 + r * 64 + k, n), count)
        learner.fit(int(4 * count / 4096), 4096, cosine(1e-3, r, rounds))
    trainee = native.net_policy(native.NativeNet(learner.average), soft=True)
    per_deal = native.match(trainee, [policy], 2, depth, deals, 77_000_001).mean(1) * 100
    return float(per_deal.mean()), float(1.96 * per_deal.std() / len(per_deal) ** .5)
