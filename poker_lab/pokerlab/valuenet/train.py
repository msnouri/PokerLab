"""Learn what every action is worth, by simulated play around the balanced player.

    python -m pokerlab.valuenet.selfplay           # first: the balanced player it learns from
    python -m pokerlab.valuenet.train              # weights.npz, T10
    python -m pokerlab.valuenet.train --exploit    # exploiter.npz, T11

Round by round:
  1. the simulator plays sessions and, at each decision of the learner, plays
     every legal action to the end of the hand with the same cards and random
     draws;
  2. the network is fitted to those results, so it learns what each action is
     worth;
  3. the next round plays the best-valued actions, so the network sees the
     spots they lead to.

The balanced player of selfplay.py finishes the learner's hand after each
action, so an action is worth what it wins when the hand is played on soundly.
At three tables in four the opponents are balanced players too. At the fourth
most are heuristic bots, and the learner has to find out what they are from
their record in earlier hands.

As in selfplay.py a critic removes most of the luck from the results. It learns
what every spot is worth to the balanced player at the same tables from what its
hands really brought in. Most hands then stop at the next decision and count the
critic's value instead of the rest of the hand.

The critic knows spots only roughly, and with it the values come out about half
a big blind too high. So the last rounds play every hand to the end. They change
the network slowly, and the result is the average of the weights before and
after them, so that it takes up the difference and not the luck.

With --exploit all tables are soft, the network is told so, and it plays its own
hands on. It learns to win as much as it can from this lab's bots.

The first round follows S55. Only numpy, scipy and a C compiler are needed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import random
import time

import numpy as np

from ..strategies import baseline_strategies, selectable_strategies
from ..tuning import SPACE
from . import native, selfplay
from .learner import HERE, SIZES, Learner, cosine, init, load, save


def opponents(seed=7, count=400):
    """The training field: every heuristic, the textbook policies, and random parameter settings."""
    registry = {s.id: s for s in selectable_strategies()}
    rng = random.Random(seed)
    named = [registry[f'S{i:02d}'] for i in range(1, 81)] + [registry[k] for k in ('T02', 'T03', 'T04')] * 4
    named += baseline_strategies('mixed') + baseline_strategies('mixed')[4:5] * 4
    out = [native.policy(s) for s in named]
    for k in range(count):
        base = rng.choice(named[:80])
        changes = {key: rng.uniform(lo, hi) for key, (lo, hi) in SPACE.items()}
        style = rng.random()
        if style < .12:      # calls far too much
            changes.update(call_margin=rng.uniform(-.25, -.02), value_equity=rng.uniform(.75, .95), bluff=0.,
                           open_fraction=rng.uniform(.4, .85), semi_bluff=0.)
        elif style < .22:    # bets and raises far too much
            changes.update(value_equity=rng.uniform(.3, .5), bluff=rng.uniform(.2, .6), cbet=rng.uniform(.6, 1.),
                           open_fraction=rng.uniform(.4, .8), semi_bluff=rng.uniform(.5, 1.))
        elif style < .32:    # folds far too much
            changes.update(call_margin=rng.uniform(.12, .35), open_fraction=rng.uniform(.04, .15), late_bonus=.05)
        out.append(native.policy(replace(base, id='X', polar=rng.random() < .25, adapt=rng.random() < .25, **changes)))
    return out


def score(me, deals=6000, seed=900_001):
    """Paired results against S55 in the library benchmark's formats, and by 50 hands in sessions with records."""
    registry = {s.id: s for s in selectable_strategies()}
    s55 = native.policy(registry['S55'])
    mixed = [native.policy(s) for s in baseline_strategies('mixed')[:5]]
    row = {}
    for name, field, n, depth in (('6max_100', mixed, 6, 100), ('6max_15', mixed, 6, 15), ('hu_100', [s55], 2, 100),
                                  ('hu_12', [s55], 2, 12)):
        count = deals * (4 if n == 2 else 1)
        gain = native.match(me, field, n, depth, count, seed) - native.match(s55, field, n, depth, count, seed)
        row[name] = round(float(gain.mean() * 100), 1)
    x = native.sessions(me, [mixed] * 200, 6, 100, 200, True, seed) * 100
    row['sessions_100'] = [round(float(x[:, k:k + 50].mean()), 1) for k in (0, 50, 100, 150)]
    return row


class Critic:
    """What every spot is worth to the balanced player, learned from what its hands really brought in."""

    def __init__(self, start, fresh, mix, rng, size=2_500_000):
        self.learner = Learner(load(start)[0] if Path(start).exists() else fresh, size, rng, fold=True)
        self.player = native.average_policy(mix)

    def study(self, threads, workers, generate, count, lr, reuse=4., batch=4096):
        """Let the balanced player make about `count` decisions and fit the results of its hands."""
        jobs = [threads.submit(generate, self.player, k, count // workers) for k in range(workers)]
        for x, cls, mask, y, _ in (job.result() for job in jobs):
            done = mask > 0  # hands without a random action after this decision
            self.learner.store(x[done], cls[done], mask[done], y[done])
        return self.learner.fit(int(reuse * count / batch), batch, lr)

    def net(self):
        return native.NativeNet(self.learner.average, fold=True)


def config(args):
    """Session length, exploration and seating used by the simulator."""
    tough, recognise = (0., 0.) if args.exploit else (args.tough, 1 - args.tough)
    return native.Config(max_session=100, max_warm=100, explore=.12, hu_share=.25, short_share=.3, equal_share=.55,
                         tough_share=tough, soft_share=recognise, keep_preflop=.5, anonymous=.6,
                         cut=.8, odd=.2, limps=.05, fixed_players=0, fixed_depth=0)


def critic_config(cfg):
    """The same tables with more random actions, because the critic judges what follows any action."""
    out = native.Config.from_buffer_copy(cfg)
    out.explore, out.keep_preflop = .3, .2
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', type=int, default=60)
    parser.add_argument('--closing', type=int, default=10, help='rounds after those, without the critic')
    parser.add_argument('--warm', type=int, default=16, help='rounds in which only the critic learns')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--states', type=int, default=250_000, help='labelled decisions per round')
    parser.add_argument('--buffer', type=int, default=3_000_000, help='labelled decisions kept for fitting')
    parser.add_argument('--batch', type=int, default=4096)
    parser.add_argument('--reuse', type=float, default=4.)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--average', type=float, default=.002)
    parser.add_argument('--tough', type=float, default=.75, help='share of tables with the balanced player')
    parser.add_argument('--exploit', action='store_true', help='train T11 instead, at soft tables only')
    parser.add_argument('--check', type=int, default=10)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--resume', default='')
    parser.add_argument('--balanced', default=str(selfplay.CASH))
    parser.add_argument('--critic', default=str(selfplay.CASH).replace('.npz', selfplay.CRITIC),
                        help='where the critic starts, if the file is there: the one self-play leaves behind')
    parser.add_argument('--out', default='')
    args = parser.parse_args()
    args.out = args.out or str(HERE / ('exploiter.npz' if args.exploit else 'weights.npz'))
    rng = np.random.default_rng(args.seed)
    s55 = native.policy({s.id: s for s in selectable_strategies()}['S55'])
    mix = native.NativeNet(load(args.balanced)[0], fold=True)
    pool, league = native.array(opponents()), native.array([native.average_policy(mix)])
    learner = Learner(load(args.resume)[0] if args.resume else init(SIZES, rng), args.buffer, rng, args.average)
    critic = None if args.exploit else Critic(args.critic, init(SIZES, rng), mix, rng)  # it knows T12's play only
    threads, log, states, start = ThreadPoolExecutor(args.workers), [], 0, time.time()
    cfg = config(args)
    native.strength_tables(args.workers)

    def study(r, count, lr):
        return critic.study(threads, args.workers, lambda me, k, n: native.generate(
            me, pool, league, critic_config(cfg), args.seed * 7_000_003 + r * 64 + k, n), count, lr)

    for r in range(args.warm if critic else 0):
        study(r, args.states, cosine(args.lr, r, args.warm))
    for r in range(args.rounds + args.closing):
        first, closing = r == 0 and not args.resume, r - args.rounds
        if closing == 0:
            learner.close()
        hero = s55 if first else native.net_policy(native.NativeNet(learner.average),
                                                   critic=critic.net() if critic and closing < 0 else None)
        count = args.states * (8 if first else 4 if closing == 0 else 1)
        lr = cosine(args.lr, r, args.rounds) if closing < 0 else cosine(args.lr / 5, closing, args.closing)
        learner.collect(threads, args.workers, lambda k, n: native.generate(
            hero, pool, league, cfg, args.seed * 1_000_003 + r * 64 + k, n), count)
        states += count
        loss = learner.fit(int(args.reuse * count / args.batch) * (2 if first else 1), args.batch, lr)
        if critic and closing < 0:
            study(args.warm + r, args.states // 4, lr / 4)
        if (r + 1) % args.check == 0 or r + 1 in (args.rounds, args.rounds + args.closing) or r < 2:
            me = native.net_policy(native.NativeNet(learner.result()), args.exploit, mix)
            log.append({'round': r + 1, 'minutes': round((time.time() - start) / 60, 1), 'states': states,
                        'loss': round(loss, 4), 'lr': round(lr, 6), **score(me)})
            print(json.dumps(log[-1]), flush=True)
            meta = {'states': states, 'rounds': r + 1, 'seed': args.seed, 'log': log}
            save(args.out, learner.result(), meta)
            if critic:
                save(args.out.replace('.npz', selfplay.CRITIC), critic.learner.average, meta)


if __name__ == '__main__':
    main()
