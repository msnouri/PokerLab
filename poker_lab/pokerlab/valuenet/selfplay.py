"""Learn a balanced player by self-play, from nothing.

    python -m pokerlab.valuenet.selfplay            # balanced.npz, T12 in cash games
    python -m pokerlab.valuenet.selfplay --prizes   # balanced_prizes.npz, T12 in sit and gos

Three networks learn side by side, in the manner of Deep CFR (Brown et al., ICML
2019).

The first holds advantages. All seats are taken by copies of the current
player. At each decision every legal action is played to the end of the hand
with the same cards and random draws, and the network learns by how much each
action did better or worse than the player's own mix of actions, on average
over the rounds so far, recent ones counting much more. The next player takes every action in proportion to its
positive advantage. This is regret matching with a network in place of a table.

Those players keep correcting each other and never settle. What settles is
their average, so the second network learns how often the players of all rounds
took each action, with later rounds counting more. In a two-player game that
average approaches an equilibrium. With networks, sampled hands and up to six
players there is no such guarantee, so evaluate.py measures how beatable the
result is.

Playing a hand to the end once says little about an action, because most of the
result is the luck of cards still to come. So a third network, the critic,
learns what each spot is worth to the current player from what its hands really
brought in, and most labels stop at the player's next decision and count that
value instead.

Deep CFR weights rounds linearly for both averages. Here the advantages forget
faster, with the cube of the round. With linear weights a hand that was once a
mistake to play took too long to come back.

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
from .learner import HERE, SIZES, Learner, cosine, cut, forward, init, load, save, widen
from .net import MIXED

CASH, PRIZES = HERE / 'balanced.npz', HERE / 'balanced_prizes.npz'
ADVANTAGES, CRITIC = '_advantages.npz', '_critic.npz'  # needed to go on training, not to play
VALUE = 1 << 2  # marks decisions whose hand was finished without a random action after them
PAY = (.65, .35)
ACTIONS = sum(1 << a for a in MIXED)


def player(path=CASH):
    """The finished player, ready to sit at a simulated table."""
    return native.average_policy(native.NativeNet(load(path)[0], fold=True))


def regret_mix(w, x, cls, mask):
    """What the player with these advantages does in each of the given spots."""
    legal = ((mask & ACTIONS)[:, None] >> np.arange(native.NACT)) & 1
    q = np.concatenate([forward(w, x[k:k + 20_000].astype(np.float32), cls[k:k + 20_000])[3] for k in range(0, len(x), 20_000)])
    p = np.maximum(q, 0) * legal
    total = p.sum(1, keepdims=True)
    best = np.eye(native.NACT)[np.where(legal, q, -np.inf).argmax(1)]
    return np.where(total > 0, p / np.where(total > 0, total, 1), best).astype(np.float32)


def config(round_no, players=0, depth=0):
    return native.Config(max_session=1, max_warm=0, explore=.1, hu_share=.3, short_share=.25, equal_share=.55,
                         tough_share=1., soft_share=0., keep_preflop=.4, anonymous=1., cut=cut(round_no), odd=.15,
                         fixed_players=players, fixed_depth=depth)


def score(me, latest, prizes=False, seed=900_001):
    """Progress: results against S55, and what the latest regret-matching player wins from the average so far."""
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
    parser.add_argument('--rounds', type=int, default=0, help='200 for cash games and 80 with --prizes unless given')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--states', type=int, default=80_000, help='labelled decisions per round')
    parser.add_argument('--window', type=int, default=4_000_000, help='most labelled decisions kept for the advantages')
    parser.add_argument('--memory', type=int, default=4_000_000, help='most decisions kept for the average player')
    parser.add_argument('--batch', type=int, default=4096)
    parser.add_argument('--reuse', type=float, default=5.)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--polish', type=int, default=2000, help='last fitting steps of the average player')
    parser.add_argument('--check', type=int, default=20)
    parser.add_argument('--players', type=int, default=0, help='train for one table size only')
    parser.add_argument('--depth', type=int, default=0, help='train for one stack depth only, in big blinds')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--prizes', action='store_true', help='sit and gos with two prizes, starting from the cash player')
    parser.add_argument('--start', default=str(CASH), help='cash player that --prizes starts from')
    parser.add_argument('--out', default='')
    args = parser.parse_args()
    args.rounds = args.rounds or (80 if args.prizes else 200)
    out = args.out or str(PRIZES if args.prizes else CASH)
    rng = np.random.default_rng(args.seed)
    begin = [widen(load(args.start.replace('.npz', end))[0]) for end in (ADVANTAGES, '.npz', CRITIC)] if args.prizes else \
            [init(SIZES, rng) for _ in range(3)]
    advantages = Learner(begin[0], args.window, rng, .005, fold=True)
    average = Learner(begin[1], args.memory, rng, .005, fold=True, mix=True)
    critic = Learner(begin[2], 8 * args.states, rng, .01, fold=True)
    threads, log, states, start = ThreadPoolExecutor(args.workers), [], 0, time.time()

    def report(r, losses):
        me, latest = (kind(native.NativeNet(who.average, fold=True)) for kind, who in
                      ((native.average_policy, average), (native.regret_policy, advantages)))
        log.append({'round': r, 'minutes': round((time.time() - start) / 60, 1), 'states': states,
                    'losses': [round(v, 4) for v in losses], **score(me, latest, args.prizes)})
        print(json.dumps(log[-1]), flush=True)
        meta = {'states': states, 'rounds': r, 'seed': args.seed, 'log': log, **({'payouts': PAY} if args.prizes else {})}
        save(out, average.average, meta)
        for end, who in ((ADVANTAGES, advantages), (CRITIC, critic)):
            save(out.replace('.npz', end), who.average, meta)

    for r in range(args.rounds):
        me = native.array([native.regret_policy(*(native.NativeNet(who.average, fold=True) for who in (advantages, critic)))])
        seed, cfg = args.seed * 1_000_003 + r * 64, config(r, args.players, args.depth)
        play = (lambda k, n: native.sng_generate(me[0], me, me, cfg, None, PAY, seed + k, n)) if args.prizes else \
               (lambda k, n: native.generate(me[0], me, me, cfg, seed + k, n))
        # The stores grow so that round t makes up 4 / (t + 4) of the advantages and 2 / (t + 2) of the average.
        # Early rounds fade out, and the players change less and less from one round to the next.
        for job in [threads.submit(play, k, args.states // args.workers) for k in range(args.workers)]:
            x, cls, mask, y, _ = job.result()
            advantages.store(x, cls, mask & ACTIONS, y, args.states * (r + 4) / 4)
            done = mask & VALUE > 0
            critic.store(x[done], cls[done], mask[done] & VALUE, y[done])
            average.store(x, cls, mask & ACTIONS, regret_mix(advantages.average, x, cls, mask), args.states * (r + 2) / 2)
            states += len(x)
        steps, lr = int(args.reuse * args.states / args.batch), cosine(args.lr, r, args.rounds)
        losses = [advantages.fit(steps, args.batch, lr), average.fit(steps // 3, args.batch, args.lr),
                  critic.fit(steps // 2, args.batch, lr)]
        if (r + 1) % args.check == 0 and r + 1 < args.rounds:
            report(r + 1, losses)
    for k in range(20):
        losses[1] = average.fit(args.polish // 20, args.batch, cosine(args.lr, k, 20))
    report(args.rounds, losses)


if __name__ == '__main__':
    main()
