"""Train the tournament networks: the cash networks, retrained to earn prize money.

    python -m pokerlab.valuenet.selfplay --prizes    # first: a balanced player who knows about the prizes
    python -m pokerlab.valuenet.tour                 # tournament.npz, T10
    python -m pokerlab.valuenet.tour --exploit       # exploiter_prizes.npz, T11

The loop is the one in train.py, critic included, inside simulated sit and
gos. A hand is scored by what the stacks it leaves are worth. ICM gives a first
answer from the chip counts alone. Every few rounds that is replaced by
continuation values learned from the tournaments themselves: the current policy
plays thousands to the end, and a small network is fitted to the prize share
each start-of-hand position really led to. Those values include what ICM
ignores, such as position, the blinds coming next, and the player's edge over
the field (compare "ICM Out!", arXiv:2608.09586, which computes them for a small
game).

Opponents are seated as in train.py: mostly the balanced player, sometimes bots
that it has to recognise, and with --exploit only bots.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from ..strategies import baseline_strategies
from . import native, selfplay
from .learner import HERE, Adam, cosine, learner_of, load, save, widen
from .selfplay import PAY
from .train import Critic, critic_config, opponents

TABLE_KEYS = ('w1', 'b1', 'w2', 'b2', 'w3', 'b3')


def fit_table(x, y, rng, w=None, epochs=6, batch=8192, lr=2e-3, hidden=(64, 32)):
    """Small network for (prize share won) - (ICM share), by least squares."""
    he = lambda n, m: (rng.standard_normal((n, m)) * np.sqrt(2 / n)).astype(np.float32)
    if w is None:
        w = {'w1': he(native.VDENSE, hidden[0]), 'b1': np.zeros(hidden[0], np.float32), 'w2': he(*hidden),
             'b2': np.zeros(hidden[1], np.float32), 'w3': he(hidden[1], 1) * .1, 'b3': np.zeros(1, np.float32)}
    opt, target = Adam(w), (y - x[:, 5])[:, None]
    held = len(x) // 20
    steps = epochs * (len(x) - held) // batch
    for step in range(steps):
        i = rng.integers(held, len(x), batch)
        a = np.maximum(x[i] @ w['w1'] + w['b1'], 0)
        b = np.maximum(a @ w['w2'] + w['b2'], 0)
        e = (b @ w['w3'] + w['b3'] - target[i]) * (2 / batch)
        db = (e @ w['w3'].T) * (b > 0)
        da = (db @ w['w2'].T) * (a > 0)
        opt.step(w, {'w3': b.T @ e, 'b3': e.sum(0), 'w2': a.T @ db, 'b2': db.sum(0), 'w1': x[i].T @ da, 'b1': da.sum(0)},
                 lr * (1 - step / steps) + 1e-5)
    a = np.maximum(x[:held] @ w['w1'] + w['b1'], 0)
    out = (np.maximum(a @ w['w2'] + w['b2'], 0) @ w['w3'] + w['b3'])[:, 0]
    return w, {'icm_error': float(((y - x[:, 5])[:held] ** 2).mean()), 'error': float(((target[:held, 0] - out) ** 2).mean())}


def learn_table(hero, pool, rng, threads, seed, tournaments, w=None):
    """Play tournaments with the current policy and fit continuation values to how they ended."""
    def play(k):
        speed = ('turbo', 'regular', 'hyper')[k % 3]
        players = 6 if k % 4 else 4
        return native.sng_play(hero, pool, players, speed, tournaments // 12, seed + k * 1_000_000, PAY,
                               record=tournaments // 12 * 120)[2:]
    parts = list(threads.map(play, range(12)))
    x, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    order = rng.permutation(len(x))
    return fit_table(x[order], y[order], rng, w)


def score(me, count=20000, seed=5):
    """Share of the prize pool against the library benchmark's mixed field."""
    field = [native.policy(s) for s in baseline_strategies('mixed')[:5]]
    shares, *_ = native.sng_play(me, field, 6, 'turbo', count, seed, PAY, fixed=True, use_reads=False)
    return {'prize_share': round(float(shares.mean()), 4), 'ci95': round(float(1.96 * shares.std() / count ** .5), 4)}


def config(args):
    tough, recognise = (0., 0.) if args.exploit else (args.tough, 1 - args.tough)
    return native.Config(max_session=1, max_warm=0, explore=.10, hu_share=0., short_share=0., equal_share=1.,
                         tough_share=tough, soft_share=recognise, keep_preflop=.5, anonymous=.6,
                         cut=.8, odd=.2, limps=.05, fixed_players=0, fixed_depth=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', default='', help="T10's or T11's cash network, or a tournament network to go on with")
    parser.add_argument('--rounds', type=int, default=30)
    parser.add_argument('--closing', type=int, default=8, help='rounds after those, without the critic')
    parser.add_argument('--warm', type=int, default=10, help='rounds in which only the critic learns')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--states', type=int, default=250_000, help='labelled decisions per round')
    parser.add_argument('--buffer', type=int, default=2_500_000, help='labelled decisions kept for fitting')
    parser.add_argument('--batch', type=int, default=0, help='1024 for each of T10\'s networks and 4096 for T11 unless given')
    parser.add_argument('--reuse', type=float, default=4.)
    parser.add_argument('--lr', type=float, default=6e-4)
    parser.add_argument('--average', type=float, default=.002)
    parser.add_argument('--tough', type=float, default=.75, help='share of tournaments with the balanced player')
    parser.add_argument('--exploit', action='store_true', help='train T11 instead, against bots only')
    parser.add_argument('--table-every', type=int, default=10, help='rounds between refits of the continuation values')
    parser.add_argument('--tournaments', type=int, default=30_000)
    parser.add_argument('--check', type=int, default=8)
    parser.add_argument('--icm-only', action='store_true', help='keep ICM as the continuation value, for comparison')
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--balanced', default=str(selfplay.PRIZES))
    parser.add_argument('--critic', default=str(selfplay.PRIZES).replace('.npz', selfplay.CRITIC),
                        help='where the critic starts, if the file is there: the one self-play leaves behind')
    parser.add_argument('--out', default='')
    args = parser.parse_args()
    args.out = args.out or str(HERE / ('exploiter_prizes.npz' if args.exploit else 'tournament.npz'))
    rng = np.random.default_rng(args.seed)
    w, _ = load(args.start or HERE / ('exploiter.npz' if args.exploit else 'weights.npz'))
    if w['w1'].shape[-2] < native.DENSE:
        w = widen(w)
        w['w4'][..., 0], w['b4'][..., 0] = 0, 0  # a cash network never learned a value for folding
    learner = learner_of(w, args.buffer, rng, args.average, fold=True)
    args.batch = args.batch or (4096 if w['w1'].ndim == 2 else 1024)
    mix = native.NativeNet(load(args.balanced)[0], fold=True)  # T10 follows it where the values are close
    pool, league = native.array(opponents()), native.array([native.average_policy(mix)])
    field = native.array(list(pool) + list(league) * round(len(pool) / len(league)))
    critic = None if args.exploit else Critic(args.critic, mix, rng, native.DENSE)
    threads, cfg = ThreadPoolExecutor(args.workers), config(args)
    table, table_w, log, start, states = None, None, [], time.time(), 0
    native.strength_tables(args.workers)

    def player(net, critic=None):
        return native.net_policy(net, args.exploit, mix, critic=critic)

    def study(r, count, lr):
        return critic.study(threads, args.workers, lambda me, k, n: native.sng_generate(
            me, pool, league, critic_config(cfg), table, PAY, args.seed * 7_000_003 + r * 64 + k, n), count, lr)

    for r in range(args.rounds + args.closing):
        closing = r - args.rounds
        if closing == 0:
            learner.close()
        net, note = native.NativeNet(learner.average, fold=True), {}
        if not args.icm_only and r % args.table_every == 0:
            table_w, note = learn_table(player(net), pool if args.exploit else field, rng, threads,
                                        40_000_000 + r * 100_000_000, args.tournaments, table_w)
            table = native.NativeTable(table_w)
        for k in range(args.warm if critic and r == 0 and closing < 0 else 0):
            study(k, args.states, cosine(args.lr, k, args.warm))
        hero = player(net, critic.net() if critic and closing < 0 else None)
        count = args.states * (4 if closing == 0 else 2 if r == 0 else 1)
        lr = cosine(args.lr, r, args.rounds) if closing < 0 else cosine(args.lr / 5, closing, args.closing)
        learner.collect(threads, args.workers, lambda k, n: native.sng_generate(
            hero, pool, league, cfg, table, PAY, args.seed * 1_000_003 + r * 64 + k, n), count)
        states += count
        loss = learner.use(args.reuse * count, args.batch, lr)
        if critic and closing < 0:
            study(args.warm + r, args.states // 4, lr / 4)
        if (r + 1) % args.check == 0 or r + 1 in (args.rounds, args.rounds + args.closing) or note:
            log.append({'round': r + 1, 'minutes': round((time.time() - start) / 60, 1), 'states': states,
                        'loss': round(loss, 4), **score(player(native.NativeNet(learner.result(), fold=True))),
                        **{k: round(v, 5) for k, v in note.items()}})
            print(json.dumps(log[-1]), flush=True)
            save(args.out, learner.result(), {'states': states, 'rounds': r + 1, 'seed': args.seed, 'payouts': PAY,
                                             'icm_only': args.icm_only, 'log': log})


if __name__ == '__main__':
    main()
