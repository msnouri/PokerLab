"""How much does a player trained only to beat one policy win from it?

For a given policy a fresh network learns from scratch at one table size and
stack depth, with copies of that policy in all the other seats. What it then
wins on new deals is a lower bound on how exploitable the policy is there:
longer training or a better learner could win more. Heads-up, an equilibrium
strategy would lose nothing on average whatever the trainee does.
`respond_prizes` does the same in sit and gos. evaluate.py runs this for S55
and T10 to T12.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..strategies import selectable_strategies
from . import native
from .learner import SIZES, Learner, cosine, init


def _trainee(generate, inputs, prizes, rounds, states, seed, workers, threads):
    """A player that learned from the decisions `generate(hero, seed, count)` returns, starting from S55's."""
    native.strength_tables(workers)
    rng = np.random.default_rng(seed)
    learner = Learner(init(SIZES, rng, inputs), 2_000_000, rng, .004, fold=prizes)
    hero = native.policy({s.id: s for s in selectable_strategies()}['S55'])
    for r in range(rounds):
        count = states * (1 if r else 3)
        learner.collect(threads, workers, lambda k, n: generate(hero, seed * 7_000_003 + r * 64 + k, n), count)
        learner.fit(int(4 * count / 4096), 4096, cosine(1e-3, r, rounds))
        hero = native.net_policy(native.NativeNet(learner.average, fold=prizes), soft=True)
    return hero


def _config(players=0, depth=0):
    return native.Config(max_session=1, max_warm=0, explore=.12, hu_share=0., short_share=0., equal_share=1.,
                         tough_share=0., soft_share=0., keep_preflop=.6, anonymous=1., cut=0., odd=0.,
                         fixed_players=players, fixed_depth=depth)


def respond(policy, depth=100, rounds=16, states=100_000, seed=1, workers=2, deals=200_000, players=2):
    """Train against `policy` alone; returns what the trainee wins in big blinds per 100 hands and its 95 % interval."""
    pool, cfg, threads = native.array([policy]), _config(players, depth), ThreadPoolExecutor(workers)
    trainee = _trainee(lambda hero, s, n: native.generate(hero, pool, None, cfg, s, n),
                       native.CASH, False, rounds, states, seed, workers, threads)
    per_deal = native.match(trainee, [policy] * (players - 1), players, depth, deals, 77_000_001).mean(1) * 100
    return float(per_deal.mean()), float(1.96 * per_deal.std() / len(per_deal) ** .5)


def respond_prizes(policy, payouts, rounds=16, states=100_000, seed=1, workers=2, tournaments=40_000):
    """The same in turbo sit and gos with five copies of `policy`: the trainee's share of the prizes in percent and its
    95 % interval. A fair share is 16.7."""
    pool, cfg, threads = native.array([policy]), _config(), ThreadPoolExecutor(workers)
    trainee = _trainee(lambda hero, s, n: native.sng_generate(hero, pool, None, cfg, None, payouts, s, n),
                       native.DENSE, True, rounds, states, seed, workers, threads)
    share = 100 * native.sng_play(trainee, pool, 6, 'turbo', tournaments, 77_000_001, payouts, use_reads=False)[0]
    return float(share.mean()), float(1.96 * share.std() / len(share) ** .5)
