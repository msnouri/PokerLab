"""Learn a balanced player by self-play, from nothing.

    python -m pokerlab.valuenet.selfplay            # balanced.npz, T12 in cash games
    python -m pokerlab.valuenet.selfplay --prizes   # balanced_prizes.npz, T12 in sit and gos

Three networks learn side by side.

The first holds advantages. All seats are taken by copies of the current
player. At each decision every legal action is played out with the same cards
and random draws, and the network learns by how much each action did better or
worse than the player's own mix of actions, on average over the rounds so far,
recent ones counting much more.

The next player prefers the better actions, but softly. It takes each one in
proportion to exp(advantage / heat), with advantages measured in pots, so an
action that is worse by one `heat` is still taken about a third as often. Two
actions that are worth nearly the same are both played, whatever the last few
thousand hands said about them. The heat falls from a fifth of the pot to a few
hundredths, so the player gets more precise while the network does. In theory
this leads to an equilibrium of a game in which everybody makes small mistakes
(a quantal response equilibrium), and to an ordinary one as the heat goes to
zero. Compare Sokota et al., "A Unified Approach to Reinforcement Learning,
Quantal Response Equilibria, and Two-Player Zero-Sum Games" (ICLR 2023).

Earlier versions followed Deep CFR (Brown et al., ICML 2019), which takes
actions in proportion to their positive advantage. Close to an equilibrium all
advantages are close to zero. Which of them come out positive is then mostly
fitting error, and three raise sizes get three chances. Those players raised or
folded where strong players call.

The players of single rounds still wander, more so the lower the heat. Their
average is steadier, so the second network learns how often the players of all
rounds took each action. Round t counts in proportion to t there, and to t cubed
for the advantages. An average that leaned as much towards the last rounds was
almost three times as beatable. With networks, sampled hands and up to six
players there is no guarantee that it ends up at an equilibrium, so evaluate.py
measures how beatable the result is.

Playing a hand to the end once says little about an action, because most of the
result is the luck of cards still to come. So a third network, the critic,
learns what each spot is worth to the current player from what its hands really
brought in, and most labels stop at the player's next decision and count that
value instead.

Even so the luck in the labels is what limits the player. That is why every
label of a run is kept, on disk, and used only about four times. Earlier
versions kept four million in memory and used each sixteen times.

With --prizes the same thing happens inside sit and gos that pay two places,
starting from the cash player. A hand is then scored by what the stacks it
leaves are worth under ICM.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from ..strategies import baseline_strategies, selectable_strategies
from . import native
from .learner import HERE, SIZES, History, Learner, cosine, cut, init, load, save, widen
from .net import MIXED

CASH, PRIZES = HERE / 'balanced.npz', HERE / 'balanced_prizes.npz'
ADVANTAGES, CRITIC = '_advantages.npz', '_critic.npz'  # needed to go on training, not to play
VALUE = 1 << 2  # marks decisions whose hand was finished without a random action after them
PAY = (.65, .35)
ACTIONS = sum(1 << a for a in MIXED)


def player(path=CASH):
    """The finished player, ready to sit at a simulated table."""
    return native.average_policy(native.NativeNet(load(path)[0], fold=True))


def config(round_no, players=0, depth=0):
    return native.Config(max_session=1, max_warm=0, explore=.1, hu_share=.3, short_share=.25, equal_share=.55,
                         tough_share=1., soft_share=0., keep_preflop=.4, anonymous=1., cut=cut(round_no), odd=.2,
                         limps=.05, fixed_players=players, fixed_depth=depth)


def score(me, latest, prizes=False, seed=900_001):
    """Progress: results against S55, and what the player of the latest round wins from the average so far."""
    if prizes:
        field = [native.policy(s) for s in baseline_strategies('mixed')[:5]]
        shares, *_ = native.sng_play(me, field, 6, 'turbo', 6000, seed, PAY, fixed=True, use_reads=False)
        return {'prize_share': round(float(shares.mean()), 4), 'ci95': round(float(1.96 * shares.std() / 6000 ** .5), 4)}
    s55 = native.policy({s.id: s for s in selectable_strategies()}['S55'])
    row = {f'hu_{d}_vs_S55': round(float(native.match(me, [s55], 2, d, 30_000, seed).mean() * 100), 1) for d in (100, 12)}
    row['hu_100_lost_to_latest'] = round(float(native.match(latest, [me], 2, 100, 30_000, seed).mean() * 100), 1)
    row['swing_6max_bb'] = round(float(np.abs(native.match(me, [me] * 5, 6, 100, 4000, seed)).mean()), 2)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', type=int, default=0, help='1000 for cash games and 400 with --prizes unless given')
    parser.add_argument('--heat', type=float, nargs=2, default=None, help='share of the pot, in the first and last round')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--states', type=int, default=50_000, help='labelled decisions per round')
    parser.add_argument('--recent', type=int, default=800_000, help='latest decisions that the critic learns from')
    parser.add_argument('--batch', type=int, default=4096)
    parser.add_argument('--reuse', type=float, default=4., help='how often a labelled decision is used for fitting')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--polish', type=int, default=3000, help='last fitting steps of the average player')
    parser.add_argument('--check', type=int, default=0, help='rounds between progress reports')
    parser.add_argument('--players', type=int, default=0, help='train for one table size only')
    parser.add_argument('--depth', type=int, default=0, help='train for one stack depth only, in big blinds')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--prizes', action='store_true', help='sit and gos with two prizes, starting from the cash player')
    parser.add_argument('--start', default='', help='player to go on from. --prizes starts from the cash player unless given')
    parser.add_argument('--out', default='')
    args = parser.parse_args()
    args.rounds = args.rounds or (400 if args.prizes else 1000)
    first, last = args.heat or ((.1, .05) if args.prizes else (.2, .03))
    start_from, out = args.start or (str(CASH) if args.prizes else ''), args.out or str(PRIZES if args.prizes else CASH)
    rng = np.random.default_rng(args.seed)
    begin = [load(start_from.replace('.npz', end))[0] if start_from else init(SIZES, rng) for end in (ADVANTAGES, '.npz', CRITIC)]
    if args.prizes and begin[0]['w1'].shape[0] < native.DENSE:
        begin = [widen(w) for w in begin]
    args.states -= args.states % args.workers
    history = History(args.rounds, args.states, begin[0]['w1'].shape[0])
    advantages = Learner(begin[0], history, rng, .005, fold=True, power=3)
    average = Learner(begin[1], history, rng, .005, fold=True, mix=True, labels='often', power=1)
    critic = Learner(begin[2], args.recent, rng, .01, fold=True)
    threads, log, states, start = ThreadPoolExecutor(args.workers), [], 0, time.time()
    check = args.check or max(1, args.rounds // 10)
    native.strength_tables(args.workers)

    def report(r, losses, heat):
        me = native.average_policy(native.NativeNet(average.average, fold=True))
        latest = native.learning_policy(native.NativeNet(advantages.average, fold=True), heat=heat)
        log.append({'round': r, 'minutes': round((time.time() - start) / 60, 1), 'states': states, 'heat': round(heat, 4),
                    'losses': [round(v, 4) for v in losses], **score(me, latest, args.prizes)})
        print(json.dumps(log[-1]), flush=True)
        meta = {'states': states, 'rounds': r, 'seed': args.seed, 'log': log, **({'payouts': PAY} if args.prizes else {})}
        save(out, average.average, meta)
        for end, who in ((ADVANTAGES, advantages), (CRITIC, critic)):
            save(out.replace('.npz', end), who.average, meta)

    for r in range(args.rounds):
        heat = first / (1 + (first / last - 1) * r / max(1, args.rounds - 1))
        nets = [native.NativeNet(who.average, fold=True) for who in (advantages, critic)]
        me = native.array([native.learning_policy(*nets, heat)])
        seed, cfg = args.seed * 1_000_003 + r * 64, config(r, args.players, args.depth)
        play = (lambda k, n: native.sng_generate(me[0], me, me, cfg, None, PAY, seed + k, n)) if args.prizes else \
               (lambda k, n: native.generate(me[0], me, me, cfg, seed + k, n))
        parts = [job.result() for job in [threads.submit(play, k, args.states // args.workers) for k in range(args.workers)]]
        x, cls, mask, y, about = (np.concatenate(part) for part in zip(*parts))
        done = mask & VALUE > 0
        critic.store(x[done], cls[done], mask[done] & VALUE, y[done])
        history.add(x, cls, mask & ACTIONS, y, about[:, 2:], rng)
        states += len(x)
        steps, lr = int(args.reuse * args.states / args.batch), cosine(args.lr, r, args.rounds)
        losses = [advantages.fit(steps, args.batch, lr), average.fit(steps // 3, args.batch, args.lr),
                  critic.fit(steps * 4 // 5, args.batch, lr)]
        if (r + 1) % check == 0 and r + 1 < args.rounds:
            report(r + 1, losses, heat)
    for k in range(20):
        losses[1] = average.fit(args.polish // 20, args.batch, cosine(args.lr, k, 20))
    report(args.rounds, losses, last)


if __name__ == '__main__':
    main()
