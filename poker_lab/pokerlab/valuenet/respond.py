"""How much does a player trained only to beat one policy win from it?

For a given policy a fresh network learns from scratch at one table size and
stack depth, with copies of that policy in all the other seats. What it then
wins on new deals is a lower bound on how exploitable the policy is there:
longer training or a better learner could win more. Heads-up, an equilibrium
strategy would lose nothing on average whatever the trainee does.

There are two kinds of trainee. `respond` learns from single hands, played to the
end against the policy. `respond_whole` learns what each action is worth against
all the hands that the policy may hold (ranges.c). Where a policy has larger
holes it finds more, but it only works against players who are networks. `respond_prizes` is the first kind in sit
and gos. evaluate.py runs them for S55 and T10 to T12.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..strategies import selectable_strategies
from . import native
from .learner import SIZES, Learner, Team, cosine, init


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


def respond_whole(policy, depth=100, rounds=150, states=20_480, seed=1, workers=2, deals=200_000, players=2, heat=(.03, .002)):
    """The same with a trainee who judges his actions for whole ranges of hands. It prefers the better ones more and more
    sharply, as in selfplay.py, and may bet every size."""
    native.strength_tables(workers)
    rng, threads, cfg = np.random.default_rng(seed), ThreadPoolExecutor(workers), _config(players, depth)
    cfg.keep_preflop = .5
    advantages, critic = (Team(init(SIZES, rng, parts=4), [4 * states] * 4, rng, .02, fold=True) for _ in range(2))
    for r in range(rounds):
        sharp, lr = heat[0] * (heat[1] / heat[0]) ** (r / (rounds - 1)), cosine(1e-3, r, rounds)
        nets = [native.NativeNet(who.average, fold=True) for who in (advantages, critic)]
        me = native.learning_policy(*nets, sharp, free=True)
        jobs = [threads.submit(native.ranges, me, cfg, seed * 7_000_003 + r * 64 + k, states // workers, 8, policy)
                for k in range(workers)]
        for job in jobs:
            x, cls, mask, y, about = job.result()
            worth, known = about[:, 2 + native.VALUE, None], np.full(len(x), 1 << native.VALUE, dtype=np.uint16)
            advantages.store(x, cls, mask, np.where(mask[:, None] >> np.arange(native.NACT) & 1, y - worth, 0))
            critic.store(x, cls, known, np.where(np.arange(native.NACT) == native.VALUE, worth, 0))
        for who in (advantages, critic):
            who.use(6 * states, 1024, lr)
    me = native.learning_policy(native.NativeNet(advantages.average, fold=True), heat=heat[1], free=True)
    per_deal = native.match(me, [policy] * (players - 1), players, depth, deals, 77_000_001).mean(1) * 100
    return float(per_deal.mean()), float(1.96 * per_deal.std() / len(per_deal) ** .5)


def respond_prizes(policy, payouts, rounds=16, states=100_000, seed=1, workers=2, tournaments=40_000):
    """The same in turbo sit and gos with five copies of `policy`: the trainee's share of the prizes in percent and its
    95 % interval. A fair share is 16.7."""
    pool, cfg, threads = native.array([policy]), _config(), ThreadPoolExecutor(workers)
    trainee = _trainee(lambda hero, s, n: native.sng_generate(hero, pool, None, cfg, None, payouts, s, n),
                       native.DENSE, True, rounds, states, seed, workers, threads)
    share = 100 * native.sng_play(trainee, pool, 6, 'turbo', tournaments, 77_000_001, payouts, use_reads=False)[0]
    return float(share.mean()), float(1.96 * share.std() / len(share) ** .5)
